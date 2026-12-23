"""Builds the C++ engine and compares it with mlx-lm on tiny random models."""
import json, shutil, subprocess, sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen2

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "engine")]
from compare import run_engine
from recovery_experiment import generate

pytestmark = pytest.mark.skipif(not shutil.which("cmake"), reason="needs CMake")
PROMPT = [5, 17, 42, 9, 88, 23, 61]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    build = tmp_path_factory.mktemp("build")
    for cmd in (["cmake", "-S", str(ROOT / "engine"), "-B", str(build), f"-DPython_EXECUTABLE={sys.executable}"],
                ["cmake", "--build", str(build), "-j", "4"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return build / "revenant"


def make_model(folder, tied):
    mx.random.seed(0)
    config = dict(model_type="qwen2", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                  num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=200,
                  rope_theta=10000.0, tie_word_embeddings=tied)
    model = qwen2.Model(qwen2.ModelArgs(**config))
    mx.eval(model.parameters())
    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (folder / "config.json").write_text(json.dumps(config))
    return model


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("n", [1, 40, 300])  # 300 makes the cache grow
def test_same_as_mlx_lm(engine, tmp_path, tied, n):
    model = make_model(tmp_path, tied)
    want, logits, _ = generate(model, PROMPT, n, set())
    got, scores, _ = run_engine(engine, tmp_path, PROMPT, n, set(), "float32")
    assert got == want
    assert np.allclose(scores, np.stack(logits), atol=1e-4)


@pytest.mark.parametrize("n", [127, 128, 129, 192, 193, 700])
def test_long_prompts(engine, tmp_path, n):
    """Only the last scores of a prompt are computed. They must be the right ones."""
    model = make_model(tmp_path, True)
    prompt = [(7 * i + i * i) % 200 for i in range(n)]
    want, logits, _ = generate(model, prompt, 5, set())
    got, scores, _ = run_engine(engine, tmp_path, prompt, 5, set(), "float32")
    assert got == want
    assert np.allclose(scores, np.stack(logits), atol=1e-4)


def test_stops_at_a_stop_token(engine, tmp_path):
    model = make_model(tmp_path, True)
    full = generate(model, PROMPT, 40, set())[0]
    got = run_engine(engine, tmp_path, PROMPT, 40, {full[10]}, "float32")[0]
    assert got == full[:full.index(full[10]) + 1]


def test_slot_cache(engine):
    r = subprocess.run([str(engine.parent / "slot_cache_test")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_scheduler(engine, tmp_path):
    make_model(tmp_path, False)
    r = subprocess.run([str(engine.parent / "engine_test"), str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("pause", [False, True])
def test_exact_after_a_crash(engine, tmp_path, pause):
    make_model(tmp_path, False)
    prompts = [[(11 * i + 5 * j) % 200 for j in range(5 + i)] for i in range(20)]
    job = tmp_path / "prompts.json"
    job.write_text(json.dumps(dict(prompts=prompts, stop=[], run=2, crash_at=20, max_tokens=50, pause=pause)))
    r = subprocess.run([str(engine.parent / "crash_test"), str(tmp_path), str(job)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_refuses_other_models(engine, tmp_path):
    make_model(tmp_path, True)
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="llama")))
    with pytest.raises(RuntimeError, match="only qwen2"):
        run_engine(engine, tmp_path, PROMPT, 5, set(), "float32")
