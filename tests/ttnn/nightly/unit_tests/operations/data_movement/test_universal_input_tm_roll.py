# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Universal I/O tests for ttnn.roll — comprehensive sharded matrix.

Covers:
  - ROW_MAJOR interleaved (DRAM/L1) — backward compatibility
  - TILE interleaved (DRAM/L1)
  - HEIGHT / WIDTH / BLOCK sharded, ROW_MAJOR (native gather kernel)
  - HEIGHT / WIDTH / BLOCK sharded, TILE tile-aligned (native whole-tile gather)
  - HEIGHT / WIDTH / BLOCK sharded, TILE non-tile-aligned (sharded untilize→roll→tilize)
  - Multi-dim rolls, higher-dim (batch/channel) rolls, last-dim within-row rolls
  - DRAM-sharded ROW_MAJOR: full-shard L1 staging (read DRAM→L1, assemble, write L1→DRAM)
  - DRAM-sharded TILE: per-tile NOC read/write (tile-size naturally DRAM-aligned)
  - Program-cache hash correctness: distinct shifts produce distinct programs
  - Optional output memory_config parameter (sharded → interleaved and vice versa)
  - COL_MAJOR shard orientation (HEIGHT / WIDTH / BLOCK, including genuinely 2D core grids)
  - Core grids with spare cores (HEIGHT / WIDTH / BLOCK), at and away from (0, 0), also on a program-cache hit
  - Program-cache hits when the cores differ in runtime-arg count (spare cores or DRAM banks, uneven transfer counts)
"""

import zlib

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc

_PCC = 0.9999

# Largest N for which arange(N) is exact in each dtype, i.e. how big a distinct-per-element fill can
# get before values start aliasing. bfloat16 has 8 significand bits, float32 has 24.
_EXACT_ARANGE_LIMIT = {torch.bfloat16: 256, torch.float32: 2**24}
_TTNN_DTYPE = {torch.bfloat16: ttnn.bfloat16, torch.float32: ttnn.float32}


# ─── shard-config helpers ─────────────────────────────────────────────────────


def _explicit_height_shard(device, ncores, sh, sw):
    compute_grid = device.compute_with_storage_grid_size()
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has {compute_grid.x * compute_grid.y} cores, test needs {ncores}")
    spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        (sh, sw),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _explicit_width_shard(device, ncores, sh, sw):
    compute_grid = device.compute_with_storage_grid_size()
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has {compute_grid.x * compute_grid.y} cores, test needs {ncores}")
    spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        (sh, sw),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def _explicit_block_shard(device, grid_y, grid_x, sh, sw):
    compute_grid = device.compute_with_storage_grid_size()
    if grid_y > compute_grid.y or grid_x > compute_grid.x:
        pytest.skip(f"Device grid ({compute_grid.y}x{compute_grid.x}) too small for {grid_y}x{grid_x}")
    spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))}),
        (sh, sw),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)


# ─── runner ───────────────────────────────────────────────────────────────────


def run_roll(device, torch_input, layout, mem_config, shifts, dims):
    ttnn_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem_config
    )
    ttnn_output = ttnn.roll(ttnn_input, list(shifts), list(dims))
    got = ttnn.to_torch(ttnn_output.cpu())
    ref = torch.roll(torch_input, list(shifts), list(dims))
    assert_with_pcc(ref.float(), got.float(), _PCC)


def run_roll_exact(
    device, shape, sh, sw, grid_x, grid_y, tensor_layout, orientation, shifts, dims, layout, dtype=torch.bfloat16
):
    """Roll on an explicit grid_x-by-grid_y core grid, compared bit-exactly.

    Every element gets a distinct value, so a gather that reads the right offset from the *wrong*
    core cannot coincide with the expected result. The fill has to stay exact in `dtype` for that
    to hold, which caps the element count (see `_EXACT_ARANGE_LIMIT`) — bfloat16 suffices for the
    small row-major shapes and keeps the 2-byte `cell_size` / `row_pitch_bytes` pitch under test,
    while a tilized shape needs float32 simply to fit.

    Also asserts the native sharded factory really ran. `native_ok` in `roll.cpp` is
    shape-dependent, and every sharded fallback reshards back to the input's config, so the output
    memory config alone would not reveal a config that had stopped reaching the factory under test.
    """
    compute_grid = device.compute_with_storage_grid_size()
    if grid_x > compute_grid.x or grid_y > compute_grid.y:
        pytest.skip(f"Device grid ({compute_grid.x}x{compute_grid.y}) too small for {grid_x}x{grid_y}")
    numel = int(torch.tensor(shape).prod())
    limit = _EXACT_ARANGE_LIMIT[dtype]
    assert numel <= limit, f"{numel} elements would alias in {dtype} (limit {limit}); fill must stay exact"
    torch_input = torch.arange(numel, dtype=torch.float32).reshape(shape).to(dtype)
    spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))}),
        (sh, sw),
        orientation,
    )
    mem_config = ttnn.MemoryConfig(tensor_layout, ttnn.BufferType.L1, spec)
    ttnn_input = ttnn.from_torch(
        torch_input, dtype=_TTNN_DTYPE[dtype], layout=layout, device=device, memory_config=mem_config
    )

    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        ttnn_output = ttnn.roll(ttnn_input, list(shifts), list(dims))
    finally:
        captured = ttnn.graph.end_graph_capture()
    # `roll.cpp` dispatches one roll_sharded per non-zero shift, so don't pin the count — the point
    # is that nothing *else* ran. Both sharded fallbacks would add device ops here: the TILE one an
    # untilize/tilize pair, the RM one an interleaved slice/concat round-trip.
    device_ops = [n for n in ttnn.graph.extract_calltrace(captured) if n.endswith("DeviceOperation")]
    assert device_ops and set(device_ops) == {"RollDeviceOperation"}, (
        f"expected only the native sharded roll factory, got {device_ops} — this config stopped "
        f"reaching the code path this test covers"
    )
    assert ttnn_output.memory_config() == mem_config, (
        f"native sharded roll must preserve the input memory config, "
        f"got {ttnn_output.memory_config()} vs {mem_config}"
    )

    got = ttnn.to_torch(ttnn_output.cpu())
    ref = torch.roll(torch_input, list(shifts), list(dims))
    if not torch.equal(ref.float(), got.float()):
        # Name the configuration and a few offending elements: a wrong shard -> core map fails on
        # some grid shapes and not others, so the grid and orientation are the diagnostic.
        bad = (ref.float() != got.float()).nonzero()
        sample = "; ".join(
            f"{tuple(idx.tolist())} expected {ref[tuple(idx.tolist())].item():g}, "
            f"got {got[tuple(idx.tolist())].item():g}"
            for idx in bad[:4]
        )
        pytest.fail(
            f"roll differs from torch.roll in {len(bad)}/{ref.numel()} elements\n"
            f"  shape={list(shape)} shard=({sh}, {sw}) grid={grid_x}x{grid_y} dtype={dtype}\n"
            f"  {tensor_layout} {orientation} {layout}\n"
            f"  shifts={list(shifts)} dims={list(dims)}\n"
            f"  first mismatches: {sample}"
        )


# ─── DRAM / L1 interleaved — backward compatibility ──────────────────────────


@pytest.mark.parametrize(
    "shape,shifts,dims,layout,mem_config",
    [
        ([1, 1, 4, 8], [2], [3], ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        ([6, 4, 5, 1], [1, -2], [0, 2], ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        ([4, 4, 8, 8], [3], [1], ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        ([1, 1, 32, 64], [16], [3], ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        ([2, 1, 64, 64], [32, -32], [2, 3], ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
        ([1, 1, 4, 8], [2], [3], ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
        ([1, 2, 64, 64], [32, -16], [2, 3], ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ],
)
def test_roll_interleaved(device, shape, shifts, dims, layout, mem_config):
    torch.manual_seed(0)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), layout, mem_config, shifts, dims)


# ─── HEIGHT_SHARDED + ROW_MAJOR (native gather kernel) ───────────────────────


@pytest.mark.parametrize(
    "shape,ncores,sh,sw,shifts,dims",
    [
        # last-dim within-row rotation
        ([1, 1, 4, 8], 4, 1, 8, [2], [3]),
        ([1, 1, 8, 16], 4, 2, 16, [4], [3]),
        ([1, 1, 8, 16], 4, 2, 16, [7], [3]),  # non-power-of-2 shift
        # height-dim page permutation
        ([1, 1, 8, 16], 4, 2, 16, [2], [2]),
        ([1, 1, 16, 8], 4, 4, 8, [3], [2]),
        # batch-dim roll
        ([2, 2, 8, 8], 4, 8, 8, [1], [0]),  # total_rows=32, sh=32//4=8
        ([4, 1, 4, 8], 4, 4, 8, [2], [0]),
        # multi-dim roll
        ([1, 1, 8, 16], 4, 2, 16, [2, 4], [2, 3]),
        # negative shift
        ([1, 1, 8, 16], 4, 2, 16, [-3], [3]),
    ],
)
def test_roll_height_sharded_row_major(device, shape, ncores, sh, sw, shifts, dims):
    torch.manual_seed(1)
    mem_config = _explicit_height_shard(device, ncores, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT, mem_config, shifts, dims)


# ─── HEIGHT_SHARDED + TILE, tile-aligned shifts (native whole-tile gather) ───


@pytest.mark.parametrize(
    "shape,ncores,sh,sw,shifts,dims",
    [
        ([1, 1, 64, 32], 2, 32, 32, [32], [3]),
        ([1, 1, 64, 64], 2, 32, 64, [32], [2]),
        ([1, 1, 128, 64], 4, 32, 64, [64], [2]),
        ([1, 1, 64, 128], 2, 32, 128, [64], [3]),
        ([1, 1, 64, 64], 2, 32, 64, [32, 32], [2, 3]),  # multi-dim tile-aligned
    ],
)
def test_roll_height_sharded_tile_aligned(device, shape, ncores, sh, sw, shifts, dims):
    torch.manual_seed(2)
    mem_config = _explicit_height_shard(device, ncores, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.TILE_LAYOUT, mem_config, shifts, dims)


# ─── HEIGHT_SHARDED with tile or shard padding (interleaved round trip) ──────


@pytest.mark.parametrize(
    "shape,layout,shifts,dims",
    [
        ([1, 40, 64], ttnn.TILE_LAYOUT, [32], [1]),  # tile-aligned shift took the native path
        ([1, 40, 64], ttnn.TILE_LAYOUT, [8], [1]),
        ([1, 40, 64], ttnn.ROW_MAJOR_LAYOUT, [8], [1]),
        ([1, 64, 48], ttnn.TILE_LAYOUT, [32], [2]),  # padded width
    ],
    ids=["tile_h_aligned_shift", "tile_h_unaligned_shift", "row_major_h", "tile_w_aligned_shift"],
)
def test_roll_height_sharded_padded(device, shape, layout, shifts, dims):
    # Regression: padding was rolled into real rows, or the op hit a TT_FATAL.
    torch.manual_seed(4)
    mem_config = _explicit_height_shard(device, 2, 32, 64)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem_config
    )

    ttnn_output = ttnn.roll(ttnn_input, shifts, dims)

    assert ttnn_output.memory_config() == ttnn_input.memory_config()
    assert torch.equal(ttnn.to_torch(ttnn_output), torch.roll(torch_input, shifts, dims))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "row_major"])
def test_roll_height_sharded_padded_zero_shift(device, layout):
    # A shift equal to the logical size is a no-op, so the padded fallback must not copy anything.
    mem_config = _explicit_height_shard(device, 2, 32, 64)
    torch_input = torch.randn([1, 40, 64], dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem_config
    )

    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        ttnn_output = ttnn.roll(ttnn_input, [40], [1])
    finally:
        captured = ttnn.graph.end_graph_capture()

    device_ops = [n for n in ttnn.graph.extract_calltrace(captured) if n.endswith("DeviceOperation")]
    assert device_ops == []
    assert torch.equal(ttnn.to_torch(ttnn_output), torch_input)


# ─── HEIGHT_SHARDED + TILE, non-tile-aligned (sharded untilize→roll→tilize) ──


@pytest.mark.parametrize(
    "shape,ncores,sh,sw,shifts,dims",
    [
        ([1, 1, 64, 64], 2, 32, 64, [5], [3]),
        ([1, 1, 64, 64], 2, 32, 64, [7], [2]),
        ([1, 1, 128, 64], 4, 32, 64, [13], [3]),
    ],
)
def test_roll_height_sharded_tile_non_aligned(device, shape, ncores, sh, sw, shifts, dims):
    torch.manual_seed(3)
    mem_config = _explicit_height_shard(device, ncores, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.TILE_LAYOUT, mem_config, shifts, dims)


# ─── WIDTH_SHARDED + ROW_MAJOR (native gather kernel, cross-shard boundary) ──


@pytest.mark.parametrize(
    "shape,ncores,sh,sw,shifts,dims",
    [
        # cross-shard last-dim roll
        ([1, 1, 1, 32], 2, 1, 16, [8], [3]),
        ([1, 1, 1, 64], 4, 1, 16, [16], [3]),
        ([1, 1, 1, 32], 2, 1, 16, [7], [3]),  # non-power-of-2
        # height-dim page permutation
        ([1, 1, 4, 32], 2, 4, 16, [2], [2]),
        ([1, 1, 8, 32], 2, 8, 16, [3], [2]),
        # negative shift
        ([1, 1, 1, 64], 4, 1, 16, [-5], [3]),
    ],
)
def test_roll_width_sharded_row_major(device, shape, ncores, sh, sw, shifts, dims):
    torch.manual_seed(4)
    mem_config = _explicit_width_shard(device, ncores, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT, mem_config, shifts, dims)


# ─── WIDTH_SHARDED + TILE, tile-aligned (native whole-tile gather) ────────────


@pytest.mark.parametrize(
    "shape,ncores,sh,sw,shifts,dims",
    [
        ([1, 1, 32, 64], 2, 32, 32, [32], [3]),
        ([1, 1, 32, 128], 4, 32, 32, [32], [3]),
        ([1, 1, 64, 128], 4, 64, 32, [64], [3]),
    ],
)
def test_roll_width_sharded_tile_aligned(device, shape, ncores, sh, sw, shifts, dims):
    torch.manual_seed(5)
    mem_config = _explicit_width_shard(device, ncores, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.TILE_LAYOUT, mem_config, shifts, dims)


# ─── WIDTH_SHARDED + TILE, non-tile-aligned (sharded untilize→roll→tilize) ───


@pytest.mark.parametrize(
    "shape,ncores,sh,sw,shifts,dims",
    [
        ([1, 1, 32, 128], 4, 32, 32, [13], [3]),
        ([1, 1, 32, 128], 4, 32, 32, [7], [3]),
    ],
)
def test_roll_width_sharded_tile_non_aligned(device, shape, ncores, sh, sw, shifts, dims):
    torch.manual_seed(6)
    mem_config = _explicit_width_shard(device, ncores, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.TILE_LAYOUT, mem_config, shifts, dims)


# ─── BLOCK_SHARDED + ROW_MAJOR (native gather kernel) ────────────────────────


@pytest.mark.parametrize(
    "shape,grid_y,grid_x,sh,sw,shifts,dims",
    [
        # last-dim within-row rotation
        ([1, 1, 4, 8], 2, 2, 2, 4, [2], [3]),
        ([1, 1, 8, 16], 2, 2, 4, 8, [4], [3]),
        ([1, 1, 8, 16], 2, 2, 4, 8, [3], [3]),  # non-power-of-2
        # height-dim roll
        ([1, 1, 8, 16], 2, 2, 4, 8, [2], [2]),
        ([1, 1, 16, 16], 2, 2, 8, 8, [4], [2]),
        # negative shift
        ([1, 1, 8, 16], 2, 2, 4, 8, [-3], [3]),
    ],
)
def test_roll_block_sharded_row_major(device, shape, grid_y, grid_x, sh, sw, shifts, dims):
    torch.manual_seed(7)
    mem_config = _explicit_block_shard(device, grid_y, grid_x, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT, mem_config, shifts, dims)


# ─── BLOCK_SHARDED + TILE, tile-aligned (native whole-tile gather) ────────────


@pytest.mark.parametrize(
    "shape,grid_y,grid_x,sh,sw,shifts,dims",
    [
        ([1, 1, 64, 64], 2, 2, 32, 32, [32], [3]),
        ([1, 1, 64, 128], 2, 2, 32, 64, [32], [2]),
        ([1, 1, 128, 64], 2, 2, 64, 32, [64], [2]),
        ([1, 1, 64, 128], 2, 2, 32, 64, [64], [3]),
        ([1, 1, 64, 64], 2, 2, 32, 32, [32, 32], [2, 3]),  # multi-dim tile-aligned
    ],
)
def test_roll_block_sharded_tile_aligned(device, shape, grid_y, grid_x, sh, sw, shifts, dims):
    torch.manual_seed(8)
    mem_config = _explicit_block_shard(device, grid_y, grid_x, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.TILE_LAYOUT, mem_config, shifts, dims)


# ─── BLOCK_SHARDED + TILE, non-tile-aligned (sharded untilize→roll→tilize) ───


@pytest.mark.parametrize(
    "shape,grid_y,grid_x,sh,sw,shifts,dims",
    [
        ([1, 1, 64, 64], 2, 2, 32, 32, [5], [3]),
        ([1, 1, 64, 64], 2, 2, 32, 32, [7], [2]),
        ([1, 1, 64, 128], 2, 2, 32, 64, [13], [3]),
    ],
)
def test_roll_block_sharded_tile_non_aligned(device, shape, grid_y, grid_x, sh, sw, shifts, dims):
    torch.manual_seed(9)
    mem_config = _explicit_block_shard(device, grid_y, grid_x, sh, sw)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.TILE_LAYOUT, mem_config, shifts, dims)


# ─── DRAM-sharded inputs: native support via DRAM bank NOC transfers ─────────


@pytest.mark.parametrize(
    "shape,sh,sw,shifts,dims",
    [
        ([1, 1, 8, 16], 2, 16, [4], [3]),  # last-dim within-row rotation
        ([1, 1, 8, 16], 2, 16, [2], [2]),  # height-dim page permutation
        ([1, 1, 16, 32], 4, 32, [8], [3]),  # larger shard
    ],
)
def test_roll_dram_sharded_row_major_native(device, shape, sh, sw, shifts, dims):
    """DRAM-sharded ROW_MAJOR roll — mode 2: full-shard L1 staging.
    Reads entire source shard from DRAM into L1, assembles the rolled result in L1 via
    element-level local copies, then writes the complete shard from L1 back to DRAM.
    All DRAM NOC transfers are shard-sized (32-byte aligned) — no sub-alignment issue.
    """
    torch.manual_seed(10)
    compute_grid = device.compute_with_storage_grid_size()
    total_h = shape[0] * shape[1] * shape[2]
    ncores = total_h // sh
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has insufficient cores ({ncores} needed)")
    shard_spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        [sh, sw],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, shard_spec)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT, mem_config, shifts, dims)


@pytest.mark.parametrize(
    "shape,sh,sw,shifts,dims",
    [
        ([1, 1, 64, 64], 32, 64, [32], [2]),  # height-dim tile permutation
        ([1, 1, 64, 128], 32, 128, [64], [3]),  # last-dim tile rotation
    ],
)
def test_roll_dram_sharded_tile_native(device, shape, sh, sw, shifts, dims):
    """DRAM-sharded TILE roll — mode 1: per-tile NOC read+write.
    Tiles are 2048 bytes (bf16), naturally satisfying the 32-byte DRAM NOC write
    alignment requirement — no full-shard staging needed.
    """
    torch.manual_seed(10)
    compute_grid = device.compute_with_storage_grid_size()
    total_h = shape[0] * shape[1] * shape[2]
    ncores = total_h // sh
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has insufficient cores ({ncores} needed)")
    shard_spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        [sh, sw],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, shard_spec)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.TILE_LAYOUT, mem_config, shifts, dims)


@pytest.mark.parametrize("first_bank", [0, 1, 3])
@pytest.mark.parametrize(
    "shape,sh,sw,layout,shifts,dims",
    [
        ([1, 1, 8, 16], 2, 16, ttnn.ROW_MAJOR_LAYOUT, [2], [2]),  # mode 2: full-shard staging
        ([1, 1, 128, 64], 32, 64, ttnn.TILE_LAYOUT, [32], [2]),  # mode 1: per-tile transfers
    ],
)
def test_roll_dram_sharded_grid_not_at_bank_zero(device, shape, sh, sw, layout, shifts, dims, first_bank):
    """DRAM-sharded roll on a shard grid that starts at bank `first_bank`. A DRAM shard grid is one
    row whose x-coordinate is the bank id, so shard i lives in bank first_bank + i, not bank i.
    Run twice on freshly allocated tensors: the second call is a program-cache hit that must pick up
    the new input and output base addresses."""
    torch.manual_seed(13)
    ncores = shape[0] * shape[1] * shape[2] // sh
    grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(first_bank, 0), ttnn.CoreCoord(first_bank + ncores - 1, 0))}
    )
    shard_spec = ttnn.ShardSpec(grid, [sh, sw], ttnn.ShardOrientation.ROW_MAJOR)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, shard_spec)

    def roll_once():
        torch_input = torch.randn(shape, dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(
            torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem_config
        )
        got = ttnn.to_torch(ttnn.roll(tt_input, shifts, dims).cpu())
        assert torch.equal(torch.roll(torch_input, shifts, dims), got)

    roll_once()
    # Shift the allocator so the second call's input and output land at different addresses.
    keep = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16), layout=layout, device=device, memory_config=mem_config
    )
    entries = device.num_program_cache_entries()
    roll_once()
    assert device.num_program_cache_entries() == entries, "second roll should reuse the cached program"
    ttnn.deallocate(keep)


# ─── Program-cache hash: distinct shifts must produce distinct programs ──────


@pytest.mark.parametrize("shift", [2, 5, 7])
def test_roll_program_cache_distinct_shifts(device, shift):
    """Rolls with different shifts on the same shape must produce correct results."""
    torch.manual_seed(11)
    shape = [1, 1, 8, 16]
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        [2, 16],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), ttnn.ROW_MAJOR_LAYOUT, mem_config, [shift], [3])


# ─── Optional output memory_config ──────────────────────────────────────────


def test_roll_output_memory_config_dram(device):
    """Roll a sharded input and request DRAM interleaved output."""
    torch.manual_seed(12)
    shape = [1, 1, 8, 16]
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        [2, 16],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    input_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    x = torch.randn(shape, dtype=torch.bfloat16)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_mc)
    out = ttnn.roll(t, [3], [3], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert_with_pcc(torch.roll(x, [3], [3]).float(), ttnn.to_torch(out.cpu()).float(), _PCC)


def test_roll_output_memory_config_l1_interleaved(device):
    """Roll an interleaved input and request L1 interleaved output."""
    torch.manual_seed(13)
    shape = [1, 1, 32, 64]
    x = torch.randn(shape, dtype=torch.bfloat16)
    t = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = ttnn.roll(t, [16], [3], memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    assert_with_pcc(torch.roll(x, [16], [3]).float(), ttnn.to_torch(out.cpu()).float(), _PCC)


# ─── COL_MAJOR shard orientation ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "shape,sh,sw,shifts,dims,layout",
    [
        ([1, 1, 8, 16], 2, 16, [2], [3], ttnn.ROW_MAJOR_LAYOUT),  # last-dim rotation
        ([1, 1, 8, 16], 2, 16, [2], [2], ttnn.ROW_MAJOR_LAYOUT),  # height-dim permutation
        ([1, 1, 64, 64], 32, 64, [32], [3], ttnn.TILE_LAYOUT),  # tile-aligned, last-dim; sh=32 for tile alignment
        ([1, 1, 64, 64], 32, 64, [32], [2], ttnn.TILE_LAYOUT),  # tile-aligned, height-dim
    ],
)
def test_roll_col_major_height_sharded(device, shape, sh, sw, shifts, dims, layout):
    """HEIGHT_SHARDED with COL_MAJOR orientation — native kernel.

    `num_cores_to_corerangeset` packs these shard counts onto a single row of cores, where the
    ROW_MAJOR and COL_MAJOR core enumerations coincide. The multi-row grids that actually
    distinguish them are covered by test_roll_col_major_height_sharded_multi_row_grid below.
    """
    torch.manual_seed(14)
    compute_grid = device.compute_with_storage_grid_size()
    total_rows = shape[0] * shape[1] * shape[2]
    ncores = total_rows // sh
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has insufficient cores for this test ({ncores} needed)")
    shard_spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        [sh, sw],
        ttnn.ShardOrientation.COL_MAJOR,
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    run_roll(device, torch.randn(shape, dtype=torch.bfloat16), layout, mem_config, shifts, dims)


# On a single row (or single column) of cores the ROW_MAJOR and COL_MAJOR enumerations agree, so
# HEIGHT/WIDTH + COL_MAJOR only diverge once the grid is genuinely 2D. These tests pin the
# shard -> core map for each sharded layout: HEIGHT on a multi-row grid used to gather whole shards
# from the wrong core, WIDTH used to index past the end of the per-core transfer table and segfault
# inside the program factory, and BLOCK on a core grid that matches its shard grid was and stays
# correct (a core grid with spare cores is covered by test_roll_block_sharded_spare_cores). The map
# itself is layout-independent, but each case is run untilized and tilized so a regression in the
# surrounding cell_h/cell_w and row-pitch arithmetic is caught too.


@pytest.mark.parametrize("grid_x,grid_y", [(8, 2), (2, 8), (4, 4)])
@pytest.mark.parametrize(
    "shifts,dims",
    [
        ([2], [2]),  # height dim: rows cross shard boundaries -> src core != dst core
        ([1], [1]),  # higher dim: whole cell-rows permute across shards
        ([3], [3]),  # last dim: rotates within each shard, src core == dst core
    ],
)
def test_roll_col_major_height_sharded_multi_row_grid(device, grid_x, grid_y, shifts, dims):
    """HEIGHT_SHARDED + COL_MAJOR on a 2D core grid: 16 shards of 2 rows over 16 cores."""
    run_roll_exact(
        device,
        [1, 2, 16, 8],
        sh=2,
        sw=8,
        grid_x=grid_x,
        grid_y=grid_y,
        tensor_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        shifts=shifts,
        dims=dims,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )


@pytest.mark.parametrize("grid_x,grid_y", [(4, 2), (2, 4)])
@pytest.mark.parametrize("shifts,dims", [([32], [2]), ([32], [3])])
def test_roll_col_major_height_sharded_multi_row_grid_tile(device, grid_x, grid_y, shifts, dims):
    """Same shard -> core map, TILE layout: 8 shards of one tile-row over 8 cores.

    The mapping code is layout-independent, so this is the tilized twin of the test above rather
    than a separate code path — it guards against a tile-only regression in cell_h/cell_w handling.
    """
    run_roll_exact(
        device,
        [1, 1, 256, 64],
        sh=32,
        sw=64,
        grid_x=grid_x,
        grid_y=grid_y,
        tensor_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        shifts=shifts,
        dims=dims,
        layout=ttnn.TILE_LAYOUT,
        dtype=torch.float32,  # 8 tile-rows of shards cannot fit inside bfloat16's exact range
    )


@pytest.mark.parametrize("grid_x,grid_y", [(8, 1), (4, 2), (2, 4), (1, 8)])
@pytest.mark.parametrize(
    "layout,shape,sh,sw,dtype,shifts,dims",
    [
        # Row-major: 2-byte cells, shard row padded from 4B up to the 16B L1 alignment.
        (ttnn.ROW_MAJOR_LAYOUT, [1, 1, 8, 16], 8, 2, torch.bfloat16, [2], [3]),
        (ttnn.ROW_MAJOR_LAYOUT, [1, 1, 8, 16], 8, 2, torch.bfloat16, [1], [2]),
        # Tilized twin: whole-tile cells, and the width split puts shard columns on other cores.
        (ttnn.TILE_LAYOUT, [1, 1, 64, 256], 64, 32, torch.float32, [32], [3]),
        (ttnn.TILE_LAYOUT, [1, 1, 64, 256], 64, 32, torch.float32, [32], [2]),
    ],
)
def test_roll_col_major_width_sharded(device, grid_x, grid_y, layout, shape, sh, sw, dtype, shifts, dims):
    """WIDTH_SHARDED + COL_MAJOR: 8 shards spread across the width, over 8 cores."""
    run_roll_exact(
        device,
        shape,
        sh=sh,
        sw=sw,
        grid_x=grid_x,
        grid_y=grid_y,
        tensor_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        shifts=shifts,
        dims=dims,
        layout=layout,
        dtype=dtype,
    )


@pytest.mark.parametrize(
    "orientation,grid_x,grid_y",
    [
        # 2 shard-rows x 4 shard-cols. ROW_MAJOR sends height->y and width->x; COL_MAJOR swaps them.
        (ttnn.ShardOrientation.ROW_MAJOR, 4, 2),
        (ttnn.ShardOrientation.COL_MAJOR, 2, 4),
    ],
)
@pytest.mark.parametrize(
    "layout,shape,sh,sw,dtype,shifts,dims",
    [
        (ttnn.ROW_MAJOR_LAYOUT, [1, 1, 16, 16], 8, 4, torch.bfloat16, [2], [3]),
        (ttnn.ROW_MAJOR_LAYOUT, [1, 1, 16, 16], 8, 4, torch.bfloat16, [4], [2]),
        # Tilized twin: both shard dimensions are split, in whole-tile cells.
        (ttnn.TILE_LAYOUT, [1, 1, 64, 128], 32, 32, torch.float32, [32], [3]),
        (ttnn.TILE_LAYOUT, [1, 1, 64, 128], 32, 32, torch.float32, [32], [2]),
    ],
)
def test_roll_block_sharded_orientations(
    device, orientation, grid_x, grid_y, layout, shape, sh, sw, dtype, shifts, dims
):
    """BLOCK_SHARDED in both orientations still matches torch.roll exactly."""
    run_roll_exact(
        device,
        shape,
        sh=sh,
        sw=sw,
        grid_x=grid_x,
        grid_y=grid_y,
        tensor_layout=ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        orientation=orientation,
        shifts=shifts,
        dims=dims,
        layout=layout,
        dtype=dtype,
    )


# ─── Core grids with spare cores ─────────────────────────────────────────────

# A shard spec may name more cores than the tensor has shards. HEIGHT/WIDTH_SHARDED put shard i on the
# i-th core of the grid, walked row-wise for ROW_MAJOR and column-wise for COL_MAJOR, so the spare
# cores trail the walk. BLOCK_SHARDED, built from a legacy shard spec as here, first trims the core
# grid to the shard grid and lays shard (r, c) on core (x0 + c, y0 + r) for ROW_MAJOR and
# (x0 + r, y0 + c) for COL_MAJOR. With more than one shard row, a spare core column (ROW_MAJOR) or row
# (COL_MAJOR) then leaves cores without a shard in the middle of that walk, and the gather has to take
# each shard's core from the buffer's placement. A spare core in the other direction trails the walk,
# like the HEIGHT/WIDTH ones.
#
# A core without a shard copies nothing, so it needs fewer runtime args than the cores that do, and so
# does the worker of a spare bank in a DRAM shard grid. The program stores the same number for every
# core, which a program-cache hit has to allow for, so each case below runs twice.


def run_roll_on_core_grid(
    device, tensor_layout, orientation, grid_start, grid_size, shape, sh, sw, layout, shifts, dims, dram=False
):
    """Roll on the core grid `grid_size` (x by y) at `grid_start`, compared bit for bit, shard by shard.

    Unlike `run_roll_exact`, the grid need not start at (0, 0) and every call gets its own data: with
    one fill per shape, a shard the op never writes could still hold the answer of an earlier call.
    The roll runs twice on freshly allocated tensors: the second call is a program-cache hit that has
    to find the shards of the new input and output on the same cores. With `dram` the tensor is
    DRAM-sharded and the grid is a row of banks (x is the bank id).
    """
    (x0, y0), (grid_x, grid_y) = grid_start, grid_size
    compute_grid = device.compute_with_storage_grid_size()
    if x0 + grid_x > compute_grid.x or y0 + grid_y > compute_grid.y:
        pytest.skip(f"Device grid ({compute_grid.x}x{compute_grid.y}) too small for {grid_x}x{grid_y} at {grid_start}")
    spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x0 + grid_x - 1, y0 + grid_y - 1))}),
        (sh, sw),
        orientation,
    )
    mem_config = ttnn.MemoryConfig(tensor_layout, ttnn.BufferType.DRAM if dram else ttnn.BufferType.L1, spec)
    case = f"{tensor_layout}{orientation}{grid_start}{grid_size}{shape}{layout}{shifts}{dims}{dram}"

    def roll_once(call):
        # Multiples of 1/8 in [-32, 32) are exact in bfloat16, so a correct roll matches bit for bit.
        torch.manual_seed(zlib.crc32(f"{case}{call}".encode()))
        torch_input = (torch.randint(-256, 256, shape) / 8).to(torch.bfloat16)
        ttnn_input = ttnn.from_torch(
            torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem_config
        )

        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        try:
            ttnn_output = ttnn.roll(ttnn_input, shifts, dims)
        finally:
            captured = ttnn.graph.end_graph_capture()
        device_ops = [n for n in ttnn.graph.extract_calltrace(captured) if n.endswith("DeviceOperation")]
        assert device_ops and set(device_ops) == {"RollDeviceOperation"}, f"expected the native roll, got {device_ops}"
        assert ttnn_output.memory_config() == mem_config, f"got {ttnn_output.memory_config()} vs {mem_config}"

        # Shards cut the tensor as a 2D grid of all the rows (every dim but the last flattened) by the width.
        got = ttnn.to_torch(ttnn_output.cpu()).float().reshape(-1, shape[-1])
        ref = torch.roll(torch_input, shifts, dims).float().reshape(-1, shape[-1])
        # Compare shard by shard, so a failure names the shards (and so the cores) that went wrong.
        wrong = {}
        for r in range(ref.shape[0] // sh):
            for c in range(ref.shape[1] // sw):
                rows, cols = slice(r * sh, (r + 1) * sh), slice(c * sw, (c + 1) * sw)
                n_wrong = int((got[rows, cols] != ref[rows, cols]).sum())
                if n_wrong:
                    wrong[(r, c)] = n_wrong
        assert not wrong, (
            f"wrong values per shard (row, col), out of {sh * sw}: {wrong}\n"
            f"  {call} call, {tensor_layout} {orientation}, grid {grid_x}x{grid_y} at {grid_start}\n"
            f"  shape={shape} shard=({sh}, {sw}) {layout} shifts={shifts} dims={dims}"
        )

    roll_once("first")
    # Shift the allocator so the second call's input and output land at different addresses.
    keep = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16), layout=layout, device=device, memory_config=mem_config
    )
    entries = device.num_program_cache_entries()
    roll_once("second")
    assert device.num_program_cache_entries() == entries, "second roll should reuse the cached program"
    ttnn.deallocate(keep)


@pytest.mark.parametrize("grid_start", [(0, 0), (2, 1)], ids=["at_0_0", "at_2_1"])
@pytest.mark.parametrize(
    "orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR], ids=["row_major", "col_major"]
)
@pytest.mark.parametrize(
    "spare_x,spare_y",
    [(0, 0), (1, 0), (0, 1), (1, 1)],
    ids=["exact_grid", "spare_col", "spare_row", "spare_col_and_row"],
)
@pytest.mark.parametrize(
    "layout,shifts,dims",
    [
        (ttnn.ROW_MAJOR_LAYOUT, [5], [3]),  # last dim: every row crosses into the next shard column
        (ttnn.ROW_MAJOR_LAYOUT, [7], [2]),  # height dim: rows cross into the next shard row
        (ttnn.TILE_LAYOUT, [32], [3]),
        (ttnn.TILE_LAYOUT, [32], [2]),
    ],
    ids=["rm_w", "rm_h", "tile_w", "tile_h"],
)
def test_roll_block_sharded_spare_cores(device, grid_start, orientation, spare_x, spare_y, layout, shifts, dims):
    """BLOCK_SHARDED [1, 1, 64, 96] in 2x3 shards, on the core grid the shards fill plus spare cores."""
    shape, sh, sw = [1, 1, 64, 96], 32, 32
    n_rows, n_cols = shape[2] // sh, shape[3] // sw
    # ROW_MAJOR lays the shard columns along x, COL_MAJOR along y.
    fit_x, fit_y = (n_cols, n_rows) if orientation == ttnn.ShardOrientation.ROW_MAJOR else (n_rows, n_cols)
    run_roll_on_core_grid(
        device,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        orientation,
        grid_start,
        (fit_x + spare_x, fit_y + spare_y),
        shape,
        sh,
        sw,
        layout,
        shifts,
        dims,
    )


@pytest.mark.parametrize(
    "orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR], ids=["row_major", "col_major"]
)
@pytest.mark.parametrize(
    "tensor_layout,shape,layout,shifts,dims",
    [
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [1, 1, 128, 32], ttnn.ROW_MAJOR_LAYOUT, [7], [2]),
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [1, 1, 128, 32], ttnn.TILE_LAYOUT, [32], [2]),
        (ttnn.TensorMemoryLayout.WIDTH_SHARDED, [1, 1, 32, 128], ttnn.ROW_MAJOR_LAYOUT, [5], [3]),
        (ttnn.TensorMemoryLayout.WIDTH_SHARDED, [1, 1, 32, 128], ttnn.TILE_LAYOUT, [32], [3]),
    ],
    ids=["height_rm", "height_tile", "width_rm", "width_tile"],
)
def test_roll_height_width_sharded_spare_cores(device, orientation, tensor_layout, shape, layout, shifts, dims):
    """HEIGHT/WIDTH_SHARDED, 4 shards of [32, 32] on a 3x2 core grid at (2, 1): two spare cores trail the walk."""
    run_roll_on_core_grid(device, tensor_layout, orientation, (2, 1), (3, 2), shape, 32, 32, layout, shifts, dims)


@pytest.mark.parametrize(
    "tensor_layout,grid_size,shape",
    [
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (3, 1), [2, 1, 48, 32]),
        (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (2, 3), [2, 1, 48, 64]),
    ],
    ids=["height", "block"],
)
def test_roll_program_cache_uneven_transfer_counts(device, tensor_layout, grid_size, shape):
    """[32, 32] shards that fill their core grid, rolled along dim 2 of a batch of two 48-row tensors.

    The middle row of shards straddles the two batch entries and takes four transfers where the other
    rows take two, so the cores differ in runtime-arg count without any spare core.
    """
    orientation = ttnn.ShardOrientation.ROW_MAJOR
    run_roll_on_core_grid(
        device, tensor_layout, orientation, (0, 0), grid_size, shape, 32, 32, ttnn.ROW_MAJOR_LAYOUT, [5], [2]
    )


@pytest.mark.parametrize("first_bank", [0, 1], ids=["at_bank_0", "at_bank_1"])
@pytest.mark.parametrize(
    "shape,sh,sw,layout,shifts,dims",
    [
        ([1, 1, 8, 16], 2, 16, ttnn.ROW_MAJOR_LAYOUT, [2], [2]),  # mode 2: full-shard staging
        ([1, 1, 128, 64], 32, 64, ttnn.TILE_LAYOUT, [32], [2]),  # mode 1: per-tile transfers
    ],
    ids=["rm", "tile"],
)
def test_roll_dram_sharded_spare_bank(device, shape, sh, sw, layout, shifts, dims, first_bank):
    """DRAM HEIGHT_SHARDED, 4 shards on a shard grid of 5 banks: the worker of the last bank has no shard."""
    orientation = ttnn.ShardOrientation.ROW_MAJOR
    run_roll_on_core_grid(
        device,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        orientation,
        (first_bank, 0),
        (5, 1),
        shape,
        sh,
        sw,
        layout,
        shifts,
        dims,
        dram=True,
    )


# rd=(2,6) shard_h=4 shift=1 dim=2: 3-source case (past reader's 2-slot `src_base`) routed via interleaved round-trip.
def test_roll_dram_sharded_row_major_ge3_source_shards_routes_via_interleaved(device):
    torch.manual_seed(51213)
    shape = [1, 2, 6, 16]
    sh, sw = 4, 16
    total_h = shape[0] * shape[1] * shape[2]
    ncores = total_h // sh
    compute_grid = device.compute_with_storage_grid_size()
    if ncores > compute_grid.x * compute_grid.y:
        pytest.skip(f"Device has insufficient cores ({ncores} needed)")
    shard_spec = ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(ncores, compute_grid, True),
        [sh, sw],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, shard_spec)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config
    )
    out = ttnn.roll(tt_in, [1], [2])
    assert_with_pcc(torch.roll(x, [1], [2]).float(), ttnn.to_torch(out.cpu()).float(), _PCC)
