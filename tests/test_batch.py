"""Checks the batch experiment's logic on a tiny random model. No download needed."""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models import qwen2

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
import batch_experiment as B

K = 12


@pytest.fixture(scope="module")
def run():
    mx.random.seed(0)
    model = qwen2.Model(qwen2.ModelArgs(
        model_type="qwen2", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=200,
        tie_word_embeddings=False))
    mx.eval(model.parameters())
    ids = [[(7 * i + 3 * j) % 200 for j in range(4 + i)] for i in range(11)]  # different lengths
    ready = [B.prefill(model, x) for x in ids]
    base, logits, saved = B.run_home(model, ready[:4], 30, set(), K)
    return model, ids, ready, base, logits, saved


def recovered(run, test, base=None):
    model, ids, ready, b, _, saved = run
    return B.recover_into(test, model, ids[0], base or b, K, saved, ready[0][0], ready[4:])


def test_batched_answer_agrees_with_running_alone(run):
    model, _, ready, _, logits, _ = run
    alone = B.run_home(model, ready[:1], 5, set())[1]
    assert np.allclose(alone[1], logits[1], atol=1e-3)


@pytest.mark.parametrize("test", B.TESTS)
def test_our_row_has_the_right_length_and_token(run, test):
    batch = recovered(run, test)
    assert batch.pending[0] == run[3][K - 1]
    assert all(c.extract(0).offset == len(run[1][0]) + K - 1 for c in batch.cache)


@pytest.mark.parametrize("test", B.TESTS)
def test_next_logits_are_close(run, test):
    assert np.allclose(recovered(run, test).step(), run[4][K], atol=1e-3)


def test_restoring_the_whole_batch_is_exact(run):
    same, _, diff, _ = B.follow(recovered(run, "restore/same"), run[3], run[4], K)
    assert same and diff == 0


def test_saved_rows_are_not_changed_by_use(run):
    before = np.array(run[5][0][0][0].keys)
    recovered(run, "restore/others").step()
    assert np.array_equal(before, np.array(run[5][0][0][0].keys))


def test_wrong_history_is_noticed(run):
    wrong = [(t + 1) % 200 for t in run[3][:K - 1]] + run[3][K - 1:]
    diff = B.follow(recovered(run, "rebuild/others", wrong), run[3], run[4], K)[2]
    assert diff > 1e-2
