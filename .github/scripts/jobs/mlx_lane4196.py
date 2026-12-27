# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import itertools
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

os.environ["UNSLOTH_IS_PRESENT"] = "1"
from unsloth_zoo.mlx import matmul as mm

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
out = parser.parse_args().out
print("MLX", mx.__version__, mx.default_device(), mm.__file__, flush=True)
assert Path(mm.__file__).resolve().is_relative_to(Path.cwd().resolve())
layouts = tables = 0
for m, bits, gs in itertools.product(range(1, 33), (2, 3, 4, 5, 6, 8), (32, 64, 128)):
    layout = mm.lane_qmm_geometry(m, 4096, 5120, gs, bits=bits, dtype=mx.bfloat16, packed=False, nax_on=False)[2]
    paired = bits == 4 or bits == 2 and gs >= 64
    assert layout.stored == (m > 8 and not (m == 9 and bits == 8 and gs == 64) or paired and m > 4)
    assert (layout.rows == 24) == (bits == 8 and 17 <= m <= 24)
    layouts += 1
print("PASS launch layouts", layouts, flush=True)
assert mx.metal.is_available(), "Metal unavailable"
for m, (bits, gs), dtype in itertools.product((5, 9, 17, 24, 25, 32), ((2, 32), (2, 128), (4, 64), (6, 32), (8, 64)), (mx.bfloat16, mx.float16)):
    groups = 5
    k = gs * groups
    data = np.random.default_rng(m).integers(-110, 111, size=(m, 2*k)).astype(np.float32)
    x = mx.array(data, dtype=dtype)[:, :k]
    table, sums = mm._lane_stored(x, gs, bits)
    padded = np.pad(data[:, :k], ((0, -m % 8), (0, 0)), mode="edge")
    tiles = padded.reshape(-1, 8, groups, gs).transpose(0, 2, 1, 3).reshape(-1, 8, gs)
    np.testing.assert_array_equal(np.asarray(sums), tiles.sum(-1))
    pairs = []
    for lane in range(32):
        row = (lane // 8 % 2) * 4 + lane % 2 * 2
        inner = lane // 16 * 4 + lane // 2 % 4
        chunk = tiles[:, row:row+2, :]
        if bits == 4 or bits == 2 and gs >= 64:
            h = 16 // bits
            block = chunk.reshape(len(tiles), 2, 4, -1, 2, h)
            part = block[:, :, inner // 2, :, inner % 2, :].reshape(len(tiles), 2, -1)
        else:
            part = chunk.reshape(len(tiles), 2, 8, -1)[:, :, inner]
        pairs.append(part.transpose(0, 2, 1).reshape(len(tiles), -1))
    np.testing.assert_array_equal(np.asarray(table.astype(mx.float32)), np.stack(pairs, axis=1))
    tables += 1
print("PASS Metal strided tables and sums", tables, flush=True)
result = dict(job="mlx_lane4196", passed=True, finished=True, summary=dict(layouts=layouts, tables=tables))
out.write_text(json.dumps(result))
print("JOB_RESULT", json.dumps(result))
