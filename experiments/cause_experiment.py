"""
What about the batch changes the answer?

An exact copy of our cache gives a different answer in a different batch. A
batch differs in several ways at once, so this changes one of them at a time.
Our own cache is always an exact copy.

  test        what is different from the batch we left
  same        nothing (control)
  words       the neighbours' words. Their lengths are the same
  slot        our position in the batch
  lengths     the lengths of shorter neighbours. The longest stays the same
  size-N      N requests, for N = 2, 3, 5, 6, 8. The longest stays the same
  longer-N    the longest neighbour has N more tokens, so everyone else is padded
              more, for N = 1, 2, 4, 8, 16, 64

Usage:
  python cause_experiment.py --quick
  python cause_experiment.py
"""
import argparse, csv, time

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm import load

from batch_experiment import Batch, follow, prefill, run_home
from recovery_experiment import PROMPTS, wilson

TESTS = ["same", "words", "slot", "lengths",
         "size-2", "size-3", "size-5", "size-6", "size-8",
         "longer-1", "longer-2", "longer-4", "longer-8", "longer-16", "longer-64"]


def size(row):
    return row[0][0].offset


def make_row(model, text, n):
    """A neighbour whose cache holds exactly n tokens of `text`."""
    cache, logits = prefill(model, (text * (n // len(text) + 1))[:n])
    return cache, int(logits.argmax())


def new_batch(test, model, saved, texts):
    """Put our restored request in a batch that differs in one way."""
    mine, home = saved[0], sorted(saved[1:], key=size)
    longest = home[-1]
    n = [size(r) for r in home]
    row = 0
    if test == "same":
        rows = saved
    elif test == "slot":
        rows, row = [saved[1], saved[2], mine, saved[3]], 2
    elif test == "words":
        rows = [mine] + [make_row(model, t, size(r)) for t, r in zip(texts, saved[1:])]
    elif test == "lengths":
        rows = [mine, longest] + [make_row(model, t, m - 5) for t, m in zip(texts, n[:2])]
    elif test.startswith("size-"):
        extra = int(test[5:]) - 2
        rows = [mine, longest] + home[:2][:extra]
        rows += [make_row(model, t, n[0]) for t in texts[:extra - 2]] if extra > 2 else []
    else:
        most = max(n[-1], size(mine)) + int(test[7:])
        rows = [mine, make_row(model, texts[0], most)] + home[:2]
    return Batch(model, [c for c, _ in rows], [t for _, t in rows], row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--crash-at", type=int, default=40)
    ap.add_argument("--quick", action="store_true", help="3 prompts, checks it works")
    args = ap.parse_args()
    k = args.crash_at

    model, tok = load(args.model)
    dt = getattr(mx, args.dtype)
    model.update(tree_map(
        lambda a: a.astype(dt) if mx.issubdtype(a.dtype, mx.floating) else a, model.parameters()))
    mx.eval(model.parameters())
    eos = set(tok.eos_token_ids)

    ids = []
    for text in PROMPTS:
        x = tok.apply_chat_template([{"role": "user", "content": text}],
                                    add_generation_prompt=True, tokenize=True)
        ids.append(list(x["input_ids"]) if hasattr(x, "keys") else list(x))
    ready = [prefill(model, x) for x in ids]

    rows, n_run, t0 = [], 3 if args.quick else len(ids), time.time()
    for p in range(n_run):
        near = [(p + j) % len(ids) for j in range(12)]
        base, logits, saved = run_home(model, [ready[i] for i in near[:4]], args.max_tokens, eos, k)
        if len(base) > k + 8:
            texts = [sum((ids[near[4 + (a + b) % 8]] for b in range(8)), []) for a in range(4)]
            for test in TESTS:
                same, first, diff, gap = follow(new_batch(test, model, saved, texts), base, logits, k)
                rows.append(dict(prompt=p, crash_at=k, test=test, same=int(same),
                                 tokens_until_change=first, first_logit_diff=diff, top2_gap=gap))
        left = (time.time() - t0) / (p + 1) * (n_run - p - 1) / 60
        print(f"prompt {p + 1}/{n_run} done, about {left:.1f} min left", flush=True)

    out = f"cause_{args.dtype}{'_quick' if args.quick else ''}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\n{args.model}  {args.dtype}  left a batch of 4 after {k} tokens\n")
    print(f"{'test':<12}{'changed':>9}{'95% range':>12}{'scores moved':>14}{'biggest first diff':>20}")
    for test in TESTS:
        r = [x for x in rows if x["test"] == test]
        c = sum(1 - x["same"] for x in r)
        moved = sum(x["first_logit_diff"] > 0 for x in r)
        lo, hi = wilson(c, len(r))
        print(f"{test:<12}{f'{c}/{len(r)}':>9}{f'{lo:.0%}-{hi:.0%}':>12}{f'{moved}/{len(r)}':>14}"
              f"{max(x['first_logit_diff'] for x in r):>20.4g}")
    if any(not x["same"] for x in rows if x["test"] == "same"):
        print("\nWARNING: the control changed, so this setup is not repeatable. Ignore the other rows.")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
