"""
Run the C++ crash test on a real model.

Usage (after building the engine):
  python engine/crash_test.py --quick
  python engine/crash_test.py
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))


def main():
    from huggingface_hub import hf_hub_download
    from mlx_lm.utils import load_tokenizer
    from recovery_experiment import PROMPTS

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--crash-at", type=int, default=40)
    ap.add_argument("--pause", action="store_true", help="also pause the request once, after it was restored")
    ap.add_argument("--quick", action="store_true", help="3 prompts")
    args = ap.parse_args()

    # compare.py has already downloaded the model.
    folder = Path(args.model) if Path(args.model).is_dir() else Path(
        hf_hub_download(args.model, "config.json", local_files_only=True)).parent
    tok = load_tokenizer(folder)
    prompts = []
    for text in PROMPTS:
        x = tok.apply_chat_template([{"role": "user", "content": text}],
                                    add_generation_prompt=True, tokenize=True)
        prompts.append(list(x["input_ids"]) if hasattr(x, "keys") else list(x))
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "prompts.json"
        job.write_text(json.dumps(dict(prompts=prompts, stop=sorted(tok.eos_token_ids), crash_at=args.crash_at,
                                       max_tokens=args.max_tokens, pause=args.pause, run=3 if args.quick else len(prompts))))
        sys.exit(subprocess.run([str(ROOT / "engine/build/crash_test"), str(folder), str(job), args.dtype]).returncode)


if __name__ == "__main__":
    main()
