"""
Does the C++ engine give the same answers as Python, bit by bit?

Runs every prompt through mlx-lm and through the engine, one request at a time,
and compares the tokens and the scores behind them.

Usage (after building the engine):
  python engine/compare.py --quick
  python engine/compare.py
"""
import argparse, subprocess, sys, tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))


def run_engine(binary, model_dir, ids, n, eos, dtype):
    """Return the engine's tokens and scores for one prompt."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "logits.safetensors"
        cmd = [str(binary), "--model", str(model_dir), "--tokens", ",".join(map(str, ids)),
               "--max-tokens", str(n), "--dtype", dtype, "--logits", str(out)]
        if eos:
            cmd += ["--stop", ",".join(map(str, sorted(eos)))]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr.strip())
        return [int(t) for t in r.stdout.split()], np.array(mx.load(str(out))["logits"]), r.stderr.strip()


def long_text(notes):
    """A long prompt. Its scores are computed in a shortcut that must not change a bit."""
    return "Summarize these notes.\n" + "".join(f"Note {i}: the {'river lamp train garden'.split()[i * i % 4]} was "
                                               f"seen on day {i * 37 % 365}.\n" for i in range(notes))


def main():
    from huggingface_hub import hf_hub_download
    from mlx.utils import tree_map
    from mlx_lm import load
    from recovery_experiment import PROMPTS, generate

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--engine", type=Path, default=ROOT / "engine/build/revenant")
    ap.add_argument("--quick", action="store_true", help="3 prompts")
    args = ap.parse_args()
    if not args.engine.exists():
        ap.error(f"{args.engine} not found. Build it first: see engine/README.md")

    model, tok = load(args.model)
    dt = getattr(mx, args.dtype)
    model.update(tree_map(
        lambda a: a.astype(dt) if mx.issubdtype(a.dtype, mx.floating) else a, model.parameters()))
    mx.eval(model.parameters())
    # load() has just downloaded the model, so find the folder it is in.
    folder = args.model if Path(args.model).is_dir() else Path(
        hf_hub_download(args.model, "config.json", local_files_only=True)).parent
    eos = set(tok.eos_token_ids)

    same_tokens = same_bits = 0
    prompts = (PROMPTS[:3] if args.quick else PROMPTS) + [long_text(n) for n in (10, 25, 60, 120, 180)]
    for i, text in enumerate(prompts):
        x = tok.apply_chat_template([{"role": "user", "content": text}],
                                    add_generation_prompt=True, tokenize=True)
        ids = list(x["input_ids"]) if hasattr(x, "keys") else list(x)
        want, logits, _ = generate(model, ids, args.max_tokens, eos)
        got, scores, speed = run_engine(args.engine, folder, ids, args.max_tokens, eos, args.dtype)
        tokens = got == want
        bits = tokens and np.array_equal(scores, np.stack(logits))
        n = min(len(got), len(want))
        diff = np.abs(scores[:n] - np.stack(logits[:n])).max()
        same_tokens += tokens
        same_bits += bits
        print(f"prompt {i + 1:>2}: tokens {'same' if tokens else 'DIFFERENT'}, "
              f"scores {'identical' if bits else f'differ by up to {diff:.4g}'}, {len(ids)} + {len(got)} tokens, {speed}", flush=True)
        if i == 0:
            print("  engine:", tok.decode(got)[:200].replace("\n", " "))
    print(f"\n{args.dtype}: same tokens {same_tokens}/{len(prompts)}, identical scores {same_bits}/{len(prompts)}")
    sys.exit(same_bits != len(prompts))


if __name__ == "__main__":
    main()
