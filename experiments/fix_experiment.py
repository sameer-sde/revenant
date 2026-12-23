"""
Can a request keep its exact answer in any batch, at BF16?

cause_experiment.py found two things that matter: padding in front of a request,
and which of MLX's size groups the batch falls in. This removes both.

  Slots       every request starts at position 0 of its own row. Shorter rows
              have unused space at the end, which is masked. Nothing shifts.
  Size group  1 request, 2 to 5, and 6 to 15 use different code in MLX 0.33 on
              M3 and later chips. A batch stays in the group it started in. If it
              would drop to 1, a spare row is added.

The `expected` column was written from the MLX source before the first run.

Usage:
  python fix_experiment.py --quick
  python fix_experiment.py
"""
import argparse, csv, statistics, time

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache

from batch_experiment import Batch, follow, prefill, run_home
from cause_experiment import make_row
from recovery_experiment import PROMPTS, step, wilson


class SlotCache:
    """One layer's KV cache. Row i holds its tokens at positions 0 to offset[i] - 1."""

    grow = 256

    def __init__(self, rows):
        self.lengths = [c.offset for c in rows]
        self.offset = mx.array(self.lengths)
        self.keys = self._stack([c.keys for c in rows])
        self.values = self._stack([c.values for c in rows])

    def _stack(self, arrays):
        size = (max(self.lengths) // self.grow + 1) * self.grow
        _, heads, _, dim = arrays[0].shape
        out = mx.zeros((len(arrays), heads, size, dim), arrays[0].dtype)
        for i, (a, n) in enumerate(zip(arrays, self.lengths)):
            out[i, :, :n] = a[0, :, :n]
        return out

    def make_mask(self, N, **_):
        if N != 1:
            raise ValueError("SlotCache decodes one token per request at a time")
        return (mx.arange(max(self.lengths) + 1)[None] <= self.offset[:, None])[:, None, None]

    def update_and_fetch(self, keys, values):
        used = max(self.lengths) + 1
        if used > self.keys.shape[2]:
            pad = [(0, 0), (0, 0), (0, self.grow), (0, 0)]
            self.keys, self.values = mx.pad(self.keys, pad), mx.pad(self.values, pad)
        at = self.offset[:, None, None, None]
        self.keys = mx.put_along_axis(self.keys, mx.broadcast_to(at, keys.shape), keys, axis=2)
        self.values = mx.put_along_axis(self.values, mx.broadcast_to(at, values.shape), values, axis=2)
        self.lengths = [n + 1 for n in self.lengths]
        self.offset = self.offset + 1
        return self.keys[..., :used, :], self.values[..., :used, :]

    def extract(self, i):
        c, n = KVCache(), self.lengths[i]
        c.keys = mx.contiguous(self.keys[i:i + 1, :, :n])
        c.values = mx.contiguous(self.values[i:i + 1, :, :n])
        c.offset = n
        return c


class SlotBatch(Batch):
    merge = SlotCache


# test: (requests in the first batch, does the source predict the same answer?)
TESTS = {
    "4: same batch": (4, True),
    "4: 4 others": (4, True),
    "4: 4 others, no crash": (4, True),
    "4: 5 requests": (4, True),
    "4: alone + spare row": (4, True),
    "4: replay, 4 others": (4, True),
    "4: alone": (4, False),
    "4: 8 requests": (4, False),
    "4: rebuild, 4 others": (4, False),
    "8: same batch": (8, True),
    "8: 8 others": (8, True),
    "8: 6 requests": (8, True),
    "8: 12 requests": (8, True),
    "8: 4 requests": (8, False),
}


def new_batch(test, model, ids, base, k, saved, prefilled, others):
    """Bring our request back and put it in its new batch. Returns (batch, tokens already out)."""
    mine, what = saved[0], test[3:]
    spare = make_row(model, ids, 1)
    if what == "same batch":
        rows = saved
    elif what.startswith("alone"):
        rows = [mine] + ([spare] if "spare" in what else [])
    elif what == "4 others, no crash":
        rows, k = [(prefilled, base[0])] + others[:3], 1
    else:
        if what.startswith("replay"):
            b = SlotBatch(model, [prefilled, spare[0]], [base[0], spare[1]])
            for t in base[1:k]:
                b.step(forced=t)
            mine = b.rows()[0]
        elif what.startswith("rebuild"):
            cache = make_prompt_cache(model)
            step(model, ids + base[:k - 1], cache)
            mine = cache, base[k - 1]
        n = int(next(w for w in what.replace(",", "").split() if w.isdigit()))
        rows = [mine] + others[:n - 1]
    return SlotBatch(model, [c for c, _ in rows], [t for _, t in rows]), k


def ms_per_step(kind, model, rows, n=30, warm=5):
    b = kind(model, [c for c, _ in rows], [t for _, t in rows])
    for _ in range(warm):
        b.step()
    s = time.perf_counter()
    for _ in range(n):
        b.step()
    return (time.perf_counter() - s) * 1000 / n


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

    rows, speed, n_run, t0 = [], {"padded": [], "slots": []}, 3 if args.quick else len(ids), time.time()
    for p in range(n_run):
        near = [ready[(p + j) % len(ids)] for j in range(len(ids))]
        others = [(c, int(l.argmax())) for c, l in near[8:]]
        home = {}
        for n in (4, 8):
            home[n] = run_home(model, near[:n], args.max_tokens, eos, k, SlotBatch)
        for test, (n, expected) in TESTS.items():
            base, logits, saved = home[n]
            if len(base) > k + 8:
                batch, start = new_batch(test, model, ids[p], base, k, saved, near[0][0], others)
                same, first, diff, gap = follow(batch, base, logits, start)
                rows.append(dict(prompt=p, crash_at=k, test=test, expected_same=int(expected), same=int(same),
                                 tokens_until_change=first, first_logit_diff=diff, top2_gap=gap))
        kinds = [("padded", Batch), ("slots", SlotBatch)]
        for name, kind in kinds if p % 2 else kinds[::-1]:
            speed[name].append(ms_per_step(kind, model, others[:4]))
        left = (time.time() - t0) / (p + 1) * (n_run - p - 1) / 60
        print(f"prompt {p + 1}/{n_run} done, about {left:.1f} min left", flush=True)

    out = f"fix_{args.dtype}{'_quick' if args.quick else ''}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\n{args.model}  {args.dtype}  slots, crash after {k} tokens")
    print("The number before the colon is the size of the first batch\n")
    print(f"{'test':<24}{'expected':>10}{'changed':>9}{'95% range':>12}{'scores moved':>14}")
    for test, (_, expected) in TESTS.items():
        r = [x for x in rows if x["test"] == test]
        if r:
            c = sum(1 - x["same"] for x in r)
            moved = sum(x["first_logit_diff"] > 0 for x in r)
            lo, hi = wilson(c, len(r))
            print(f"{test:<24}{'same' if expected else 'changes':>10}{f'{c}/{len(r)}':>9}"
                  f"{f'{lo:.0%}-{hi:.0%}':>12}{f'{moved}/{len(r)}':>14}")
    for name, ms in speed.items():
        print(f"\n{name:<8}{statistics.median(ms):.1f} ms per step, batch of 4", end="")
    if any(not x["same"] for x in rows if x["test"].endswith("same batch")):
        print("\n\nWARNING: a control changed, so this setup is not repeatable. Ignore the other rows.", end="")
    print(f"\n\nSaved {out}")


if __name__ == "__main__":
    main()
