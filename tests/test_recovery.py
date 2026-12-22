"""Checks the experiment's logic on a tiny random model. No download needed."""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import qwen2

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
import recovery_experiment as R

PROMPT = [5, 17, 42, 9, 88, 23, 61]
K, CKPT = 20, 16
METHODS = ["rebuild", "replay", "restore", "ckpt+replay", "ckpt+rebuild"]


@pytest.fixture(scope="module")
def run():
    mx.random.seed(0)
    model = qwen2.Model(qwen2.ModelArgs(
        model_type="qwen2", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=200,
        tie_word_embeddings=False))
    mx.eval(model.parameters())
    toks, logits, snaps = R.generate(model, PROMPT, 40, set(), {K, CKPT})
    return model, toks, logits, snaps


def test_no_crash_is_repeatable(run):
    model, toks, _, _ = run
    assert R.generate(model, PROMPT, 40, set())[0] == toks


@pytest.mark.parametrize("method", METHODS)
def test_recovered_cache_has_the_right_length(run, method):
    model, toks, _, snaps = run
    cache, _ = R.recover(method, model, PROMPT, toks[:K], snaps, CKPT)
    assert all(c.offset == len(PROMPT) + K for c in cache)


@pytest.mark.parametrize("method", METHODS)
def test_next_token_logits_are_close(run, method):
    model, toks, logits, snaps = run
    _, got = R.recover(method, model, PROMPT, toks[:K], snaps, CKPT)
    assert np.allclose(np.array(got), logits[K], atol=1e-3)


def test_snapshot_round_trip_is_exact(run):
    model, _, _, snaps = run
    again, size = R.snapshot(R.restore(model, snaps[K][0]))
    assert size == snaps[K][1]
    for a, b in zip(again, snaps[K][0]):
        for (x, dx), (y, dy) in zip(a, b):
            assert dx == dy and np.array_equal(x, y)


def test_corrupted_cache_is_noticed(run):
    model, toks, logits, snaps = run
    cache = R.restore(model, snaps[K][0])
    cache[0].values = cache[0].values * -3
    got = R.step(model, toks[K - 1:K], cache)
    assert R.compare(model, cache, got, toks, logits, K)[2] > 1e-2


def test_wilson_range():
    assert R.wilson(0, 20)[0] == 0.0
    lo, hi = R.wilson(10, 20)
    assert lo < 0.5 < hi
