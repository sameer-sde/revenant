"""Checks the slot layout on a tiny random model. No download needed."""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import qwen2

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
import fix_experiment as F

K = 12


@pytest.fixture(scope="module")
def run():
    mx.random.seed(0)
    model = qwen2.Model(qwen2.ModelArgs(
        model_type="qwen2", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=200,
        tie_word_embeddings=False))
    mx.eval(model.parameters())
    ids = [[(7 * i + 3 * j) % 200 for j in range(4 + i)] for i in range(20)]  # different lengths
    ready = [F.prefill(model, x) for x in ids]
    home = {n: F.run_home(model, ready[:n], 30, set(), K, F.SlotBatch) for n in (4, 8)}
    others = [(c, int(l.argmax())) for c, l in ready[8:]]
    return model, ids, ready, home, others


def build(run, test):
    model, ids, ready, home, others = run
    base, logits, saved = home[F.TESTS[test][0]]
    batch, start = F.new_batch(test, model, ids[0], base, K, saved, ready[0][0], others)
    return batch, start, base, logits, saved


def test_slots_agree_with_the_padded_layout(run):
    model, _, ready, home, _ = run
    toks, logits, _ = F.run_home(model, ready[:4], 30, set())
    assert toks == home[4][0]
    assert np.allclose(logits, home[4][1], atol=1e-3)


@pytest.mark.parametrize("test", F.TESTS)
def test_our_request_is_back_at_position_zero(run, test):
    batch, start, base, logits, saved = build(run, test)
    assert batch.pending[0] == base[start - 1]
    c = batch.cache[0]
    assert c.lengths[0] == len(run[1][0]) + start - 1
    if start == K:
        want = saved[0][0][0].keys
        assert np.allclose(np.array(c.keys[0, :, :c.lengths[0]]), np.array(want[0]), atol=1e-4)
    assert np.allclose(batch.step(), logits[start], atol=1e-3)


@pytest.mark.parametrize("test,n", [("4: alone", 1), ("4: alone + spare row", 2), ("4: 5 requests", 5),
                                    ("4: 8 requests", 8), ("8: 6 requests", 6), ("8: 12 requests", 12),
                                    ("8: 4 requests", 4), ("4: replay, 4 others", 4)])
def test_batch_sizes(run, test, n):
    assert len(build(run, test)[0].pending) == n


def test_unused_space_is_never_read(run):
    a, b = build(run, "4: 4 others")[0], build(run, "4: 4 others")[0]
    for c in b.cache:
        free = (mx.arange(c.keys.shape[2])[None] >= c.offset[:, None])[:, None, :, None]
        c.keys, c.values = mx.where(free, 1e3, c.keys), mx.where(free, 1e3, c.values)
    for _ in range(5):
        assert np.array_equal(a.step(), b.step())


def test_growing_keeps_the_answer(run, monkeypatch):
    model, _, ready, home, _ = run
    monkeypatch.setattr(F.SlotCache, "grow", 8)
    assert F.run_home(model, ready[:4], 30, set(), kind=F.SlotBatch)[0] == home[4][0]


def test_control_is_exact(run):
    batch, start, base, logits, _ = build(run, "4: same batch")
    same, _, diff, _ = F.follow(batch, base, logits, start)
    assert same and diff == 0
