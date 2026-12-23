"""
Does recovery still match when other requests share the batch?

Phase 0 ran one request at a time. A real server decodes many together, and the
batch a request joins after a crash is not the batch it left.

The first worker decodes our request with 3 others. It "dies" after k tokens.
We recover our request, put it in a new batch, and compare with the answer the
first batch would have given.

  test                 how our cache comes back        batch it joins
  rerun                (no crash, control)             the same
  restore/same         exact copy                      the same 4 requests (control)
  restore/others       exact copy                      4, different neighbours
  restore/alone        exact copy                      1
  restore/8            exact copy                      8
  replay-alone/others  one by one, by itself           4, different neighbours
  replay-batch/others  one by one, in a batch of 4     4, different neighbours
  rebuild/others       one pass                        4, different neighbours

Usage:
  python batch_experiment.py --quick
  python batch_experiment.py
  python batch_experiment.py --dtype float32
"""
import argparse, csv, time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.models.cache import BatchKVCache, make_prompt_cache

from recovery_experiment import PROMPTS, step, wilson

TESTS = ["restore/same", "restore/others", "restore/alone", "restore/8",
         "replay-alone/others", "replay-batch/others", "rebuild/others"]


class Batch:
    """Requests decoded together. Our request is row `row`, 0 unless stated.

    `caches` holds one single-request cache per row and `pending` the token each
    row feeds next. Merging copies the caches, so the originals can be reused.
    """

    merge = staticmethod(BatchKVCache.merge)  # how rows are laid out in memory

    def __init__(self, model, caches, pending, row=0):
        self.model, self.pending, self.row = model, list(pending), row
        self.cache = [self.merge([c[i] for c in caches]) for i in range(len(caches[0]))]

    def step(self, forced=None):
        """Feed every row's token. Return our logits. `forced` sets our next token."""
        logits = self.model(mx.array(self.pending)[:, None], cache=self.cache)[:, -1].astype(mx.float32)
        nxt = mx.argmax(logits, axis=-1)
        mx.eval(logits, nxt, [(c.keys, c.values) for c in self.cache])
        self.pending = nxt.tolist()
        if forced is not None:
            self.pending[self.row] = forced
        return np.array(logits[self.row])

    def rows(self):
        """Every row as (single-request cache, pending token)."""
        out = [([c.extract(i) for c in self.cache], t) for i, t in enumerate(self.pending)]
        mx.eval([(c.keys, c.values) for row, _ in out for c in row])
        return out


def prefill(model, ids):
    cache = make_prompt_cache(model)
    logits = np.array(step(model, ids, cache))
    return cache, logits


def top2_gap(logits):
    a, b = np.partition(logits, -2)[-2:]
    return float(b - a)


def run_home(model, reqs, n, eos, k=None, kind=Batch):
    """Decode the first batch with no crash. Returns row 0's tokens, logits and all rows at k."""
    batch = kind(model, [c for c, _ in reqs], [int(l.argmax()) for _, l in reqs])
    logits, toks, all_logits, saved = reqs[0][1], [], [], None
    while True:
        t = int(logits.argmax())
        toks.append(t)
        all_logits.append(logits)
        if t in eos or len(toks) >= n:
            return toks, all_logits, saved
        if len(toks) == k:
            saved = batch.rows()
        logits = batch.step()


def recover_into(test, model, ids, base, k, saved, prefilled, others):
    """Rebuild our request after the crash and return the batch it joins, ready to step."""
    how, where = test.split("/")
    neighbours = {"same": saved[1:],
                  "others": [(c, int(l.argmax())) for c, l in others[:3]],
                  "alone": [],
                  "8": [(c, int(l.argmax())) for c, l in others[:7]]}[where]
    if how == "restore":
        mine = saved[0][0]
    elif how == "rebuild":
        mine = make_prompt_cache(model)
        step(model, ids + base[:k - 1], mine)
    elif how == "replay-alone":
        mine = make_prompt_cache(model)
        step(model, ids, mine)
        for t in base[:k - 1]:
            step(model, [t], mine)
    else:
        batch = Batch(model, [prefilled] + [c for c, _ in neighbours], [base[0]] + [t for _, t in neighbours])
        for t in base[1:k]:
            batch.step(forced=t)
        return batch
    return Batch(model, [mine] + [c for c, _ in neighbours], [base[k - 1]] + [t for _, t in neighbours])


def follow(batch, base, base_logits, k):
    """Continue until the end or the first different token."""
    first = None
    for i in range(k, len(base)):
        logits = batch.step()
        if first is None:
            first = float(np.abs(logits - base_logits[i]).max())
        if int(logits.argmax()) != base[i]:
            return False, i - k, first, top2_gap(base_logits[i])
    return True, "", first, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--crash-at", type=int, default=40)
    ap.add_argument("--quick", action="store_true", help="3 prompts, checks it works")
    args = ap.parse_args()
    k = args.crash_at
    if k < 2:
        ap.error("--crash-at must be at least 2")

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

    rows, gaps, n_run, t0 = [], [], 3 if args.quick else len(PROMPTS), time.time()

    def add(p, test, same, first, diff, gap):
        rows.append(dict(prompt=p, crash_at=k, test=test, same=int(same),
                         tokens_until_change=first, first_logit_diff=diff, top2_gap=gap))

    for p in range(n_run):
        near = [ready[(p + j) % len(ready)] for j in range(11)]
        home, others = near[:4], near[4:]
        base, bl, saved = run_home(model, home, args.max_tokens, eos, k)
        again, al, _ = run_home(model, home, args.max_tokens, eos)
        add(p, "rerun", again == base, "",
            max(float(np.abs(a - b).max()) for a, b in zip(al, bl)), "")
        if len(base) > k + 8:
            gaps += [top2_gap(l) for l in bl[k:]]
            for test in TESTS:
                batch = recover_into(test, model, ids[p], base, k, saved, home[0][0], others)
                add(p, test, *follow(batch, base, bl, k))
        left = (time.time() - t0) / (p + 1) * (n_run - p - 1) / 60
        print(f"prompt {p + 1}/{n_run} done, about {left:.1f} min left", flush=True)

    out = f"batch_{args.dtype}{'_quick' if args.quick else ''}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\n{args.model}  {args.dtype}  batch of 4, crash after {k} tokens\n")
    print(f"{'test':<21}{'changed':>9}{'95% range':>12}{'first logit diff':>18}")
    for test in ["rerun"] + TESTS:
        r = [x for x in rows if x["test"] == test]
        if r:
            c = sum(1 - x["same"] for x in r)
            lo, hi = wilson(c, len(r))
            print(f"{test:<21}{f'{c}/{len(r)}':>9}{f'{lo:.0%}-{hi:.0%}':>12}"
                  f"{max(x['first_logit_diff'] for x in r):>18.4g}")

    hit = [x["top2_gap"] for x in rows if x["top2_gap"] != ""]
    if hit:
        print("\nCould a small gap between the top two words warn us?")
        print(f"{'gap at most':<13}{'changes caught':>16}{'words flagged':>15}")
        for g in (0, 0.125, 0.25, 0.5, 1.0):
            print(f"{g:<13}{f'{sum(h <= g for h in hit)}/{len(hit)}':>16}"
                  f"{sum(x <= g for x in gaps) / len(gaps):>15.1%}")
    if any(not x["same"] for x in rows if x["test"] in ("rerun", "restore/same")):
        print("\nWARNING: a control changed, so this setup is not repeatable. Ignore the other rows.")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
