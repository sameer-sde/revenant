"""Checks that each test changes only what it says, on a tiny random model."""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import qwen2

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
import cause_experiment as C

K = 12


@pytest.fixture(scope="module", params=[(4, 5, 6, 7), (9, 5, 6, 7)], ids=["ours-short", "ours-longest"])
def run(request):
    mx.random.seed(0)
    model = qwen2.Model(qwen2.ModelArgs(
        model_type="qwen2", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=200,
        tie_word_embeddings=False))
    mx.eval(model.parameters())
    ready = [C.prefill(model, [(7 * i + 3 * j) % 200 for j in range(n)]) for i, n in enumerate(request.param)]
    base, logits, saved = C.run_home(model, ready, 30, set(), K)
    texts = [[(11 * a + 5 * j + 1) % 200 for j in range(10)] for a in range(4)]
    return model, base, logits, saved, texts


def shape(batch):
    c = batch.cache[0]
    return len(batch.pending), c._idx, c.left_padding.tolist()


def build(run, test):
    model, _, _, saved, texts = run
    return C.new_batch(test, model, saved, texts)


@pytest.mark.parametrize("test", C.TESTS)
def test_our_request_survives_the_move(run, test):
    _, base, logits, saved, _ = run
    batch = build(run, test)
    assert batch.pending[batch.row] == base[K - 1]
    got, want = batch.cache[0].extract(batch.row), saved[0][0][0]
    assert np.array_equal(np.array(got.keys), np.array(want.keys[..., :want.offset, :]))
    assert np.allclose(batch.step(), logits[K], atol=1e-3)


def test_words_keeps_every_shape(run):
    assert shape(build(run, "words")) == shape(build(run, "same"))
    assert build(run, "words").pending != build(run, "same").pending


@pytest.mark.parametrize("test,n", [("lengths", 4), ("slot", 4), ("size-2", 2), ("size-3", 3),
                                    ("size-5", 5), ("size-6", 6), ("size-8", 8)])
def test_total_length_is_kept(run, test, n):
    size, total, _ = shape(build(run, test))
    assert size == n and total == shape(build(run, "same"))[1]


@pytest.mark.parametrize("extra", [1, 2, 4, 8, 16, 64])
def test_longer_adds_exactly_that_much(run, extra):
    size, total, pad = shape(build(run, f"longer-{extra}"))
    before = shape(build(run, "same"))
    assert (size, total, pad[0]) == (4, before[1] + extra, before[2][0] + extra)


def test_control_is_exact(run):
    same, _, diff, _ = C.follow(build(run, "same"), run[1], run[2], K)
    assert same and diff == 0
