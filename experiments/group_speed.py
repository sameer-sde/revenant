"""
What does it cost to keep every request in a group of 2 to 5?

A request keeps its exact answer only inside one size group. Two rules would
allow recovery into any batch on any worker:

  small  groups of 2 to 5 that take turns. One user alone gets a spare row
  large  one batch of 6 to 15. Empty places get spare rows

This times one round, in which every user gets one token, for both rules.
Order is shuffled and each batch is warmed up, because recovery_experiment.py
always ran its methods in the same order and gave an odd timing.

Usage:
  python group_speed.py
"""
import argparse, csv, random, statistics, time

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm import load

from batch_experiment import prefill
from fix_experiment import SlotBatch
from recovery_experiment import PROMPTS


def small(users):
    """Group sizes, as even as possible, each from 2 to 5."""
    n = max(users, 2)
    groups = -(-n // 5)
    return [n // groups + (i < n % groups) for i in range(groups)]


def large(users):
    return [max(users, 6)]


RULES = {"small": small, "large": large}


def time_round(model, rows, sizes, rounds, warm=5):
    """Median milliseconds for every group to take one step."""
    batches, at = [], 0
    for n in sizes:
        part = [rows[(at + i) % len(rows)] for i in range(n)]
        batches.append(SlotBatch(model, [c for c, _ in part], [t for _, t in part]))
        at += n
    times = []
    for i in range(warm + rounds):
        s = time.perf_counter()
        for b in batches:
            b.step()
        if i >= warm:
            times.append((time.perf_counter() - s) * 1000)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--users", type=int, nargs="+", default=[1, 2, 5, 6, 10, 15])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    if min(args.users) < 1 or max(args.users) > 15:
        ap.error("--users must be from 1 to 15")

    model, tok = load(args.model)
    dt = getattr(mx, args.dtype)
    model.update(tree_map(
        lambda a: a.astype(dt) if mx.issubdtype(a.dtype, mx.floating) else a, model.parameters()))
    mx.eval(model.parameters())
    rows = []
    for text in PROMPTS:
        x = tok.apply_chat_template([{"role": "user", "content": text}],
                                    add_generation_prompt=True, tokenize=True)
        cache, logits = prefill(model, list(x["input_ids"]) if hasattr(x, "keys") else list(x))
        rows.append((cache, int(logits.argmax())))

    out, rng, ms = [], random.Random(0), {}
    for rep in range(args.repeats):
        jobs = [(u, r) for u in args.users for r in RULES]
        rng.shuffle(jobs)
        for u, r in jobs:
            t = time_round(model, rows, RULES[r](u), args.rounds)
            ms.setdefault((u, r), []).append(t)
            out.append(dict(repeat=rep, users=u, rule=r, groups="+".join(map(str, RULES[r](u))), ms_per_round=t))
        print(f"repeat {rep + 1}/{args.repeats} done", flush=True)

    name = f"group_speed_{args.dtype}.csv"
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, out[0].keys())
        w.writeheader()
        w.writerows(out)

    print(f"\n{args.model}  {args.dtype}  median (lowest to highest repeat)\n")
    print(f"{'users':>5}  {'small':<7}{'ms per round':>22}  {'large':<6}{'ms per round':>22}{'small / large':>15}")
    for u in args.users:
        cells, mid = [], {}
        for r in RULES:
            t = ms[u, r]
            mid[r] = statistics.median(t)
            cells += ["+".join(map(str, RULES[r](u))), f"{mid[r]:.1f} ({min(t):.1f} to {max(t):.1f})"]
        print(f"{u:>5}  {cells[0]:<7}{cells[1]:>22}  {cells[2]:<6}{cells[3]:>22}{mid['small'] / mid['large']:>15.2f}")
    print("\nBelow 1.00, small groups are faster. Each user gets one token per round.")
    print(f"Saved {name}")


if __name__ == "__main__":
    main()
