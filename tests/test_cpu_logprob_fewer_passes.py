# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""CPU chunked log-probs skip the unit logit-scale / temperature multiplies and take the top-1 index from the
softmax's own row max: every output and the hidden gradient are bit-identical to the
UNSLOTH_CPU_LOGPROB_FEWER_PASSES=0 path, including tied maxima (the first maximal index, as argmax)."""

import itertools

import pytest
import torch


def _run(monkeypatch, flag, hidden, weight, targets, temperature, softcap, scale, rows):
    from unsloth_zoo.cpu.ops import cpu_chunked_log_probs
    monkeypatch.setenv("UNSLOTH_CPU_LOGPROB_FEWER_PASSES", flag)
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(weight.shape[0] * rows))
    h = hidden.clone().requires_grad_()
    out = cpu_chunked_log_probs(h, weight, None, targets, temperature, 0, softcap, scale)
    (out[0].sum() + out[1].sum()).backward()
    return [x for x in out if x is not None] + [h.grad]


def _inputs(dtype, vocab):
    torch.manual_seed(0)
    n, width = 23, 32
    hidden = torch.randn(n, width).to(dtype)
    weight = (torch.randn(vocab, width) * 0.2).to(dtype)
    # Rows 3 and 9 of the head share the largest logit on the first rows: a tie argmax resolves to index 3.
    weight[3] = weight[9] = hidden[:4].float().mean(0).to(dtype) * 4
    targets = torch.randint(0, vocab, (n,))
    targets[:2] = 3
    targets[2:4] = 9
    return hidden, weight, targets


@pytest.mark.parametrize("dtype, temperature, scale, softcap", list(itertools.product(
    (torch.float32, torch.bfloat16), (1.0, 0.7), (1.0, 0.5), (None, 30.0))))
def test_bitwise_with_kill_switch(monkeypatch, dtype, temperature, scale, softcap):
    from unsloth_zoo.cpu import ops
    hidden, weight, targets = _inputs(dtype, 300)
    before = ops.LOGPROB_FEWER_PASSES_ENGAGED[0]
    off = _run(monkeypatch, "0", hidden, weight, targets, temperature, softcap, scale, rows = 5)
    assert ops.LOGPROB_FEWER_PASSES_ENGAGED[0] == before
    on = _run(monkeypatch, "1", hidden, weight, targets, temperature, softcap, scale, rows = 5)
    assert len(on) == len(off) == 6
    for a, b in zip(off, on):
        assert torch.equal(a, b)
    engaged = ops.LOGPROB_FEWER_PASSES_ENGAGED[0] - before
    # 23 rows in chunks of 5, forward plus the entropy gradient's recompute
    assert engaged == (10 if temperature == 1.0 else 0)
    top1 = on[4]
    assert top1[:2].all() and not top1[2:4].any()  # tie: index 3 wins, as torch.argmax


def test_top1_matches_argmax_with_nan(monkeypatch):
    hidden, weight, targets = _inputs(torch.float32, 64)
    hidden[5, 0] = float("nan")
    targets[6] = int((hidden[6] @ weight.t()).argmax())
    off = _run(monkeypatch, "0", hidden, weight, targets, 1.0, None, 1.0, rows = 4)
    on = _run(monkeypatch, "1", hidden, weight, targets, 1.0, None, 1.0, rows = 4)
    assert torch.equal(off[4], on[4]) and bool(on[4][6])
    for a, b in zip(off, on):
        assert torch.equal(a.nan_to_num(), b.nan_to_num()) and torch.equal(a.isnan(), b.isnan())


def test_transformed_logits_unit_multiplies_skipped(monkeypatch):
    from unsloth_zoo.cpu.ops import _transformed_logits
    torch.manual_seed(1)
    hidden, weight = torch.randn(4, 8), torch.randn(16, 8)
    monkeypatch.setenv("UNSLOTH_CPU_LOGPROB_FEWER_PASSES", "1")
    z, slope = _transformed_logits(hidden, weight, None, 1.0, None, 1.0)
    monkeypatch.setenv("UNSLOTH_CPU_LOGPROB_FEWER_PASSES", "0")
    z0, slope0 = _transformed_logits(hidden, weight, None, 1.0, None, 1.0)
    assert torch.equal(z, z0) and slope == slope0 == 1.0
    # A tensor scale is never treated as a unit one.
    z2, _ = _transformed_logits(hidden, weight, None, 1.0, None, torch.tensor(2.0))
    assert torch.equal(z2, z0 * 2)
