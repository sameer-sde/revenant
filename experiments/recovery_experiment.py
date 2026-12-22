"""
Does crash recovery change an LLM's answer?

We generate an answer normally, then pretend the worker died after k tokens,
recover in several ways, and check whether the rest of the answer is identical.

  rerun        control: generate again with no crash (must always match)
  rebuild      re-read prompt + delivered tokens in ONE pass (fast, common)
  replay       re-read the prompt, then feed delivered tokens ONE BY ONE
  restore      load a full KV-cache copy taken at the crash point
  ckpt+replay  load the last periodic checkpoint, replay missing tokens one by one
  ckpt+rebuild load the last periodic checkpoint, process missing tokens in one pass

Usage:
  python recovery_experiment.py --quick          # 3 prompts, checks it works
  python recovery_experiment.py                  # the real run
  python recovery_experiment.py --dtype float32  # same test, higher precision
"""
import argparse, csv, math, statistics, time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

PROMPTS = [
    "Explain how a refrigerator works.",
    "Write a short story about a lighthouse keeper who finds a map.",
    "Write a Python function that merges two sorted lists, then explain it.",
    "What are the main causes of inflation?",
    "A train travels 180 km in 2.5 hours, then 90 km in 1 hour. Find its average speed, step by step.",
    "Describe the water cycle to a ten-year-old.",
    "Compare TCP and UDP and say when to use each.",
    "Plan a three-day trip to Hyderabad.",
    "Explain why the sky is blue.",
    "Write a polite email asking a professor for a project extension.",
    "What is a hash table and how does it handle collisions?",
    "Summarise the causes of the First World War.",
    "Give me a recipe for vegetable biryani.",
    "Explain gradient descent with an example.",
    "What are the pros and cons of remote work?",
    "Write a dialogue between the Sun and the Moon.",
    "How do vaccines train the immune system?",
    "Explain database indexing and its costs.",
    "If 3 pens and 2 books cost 130, and 1 pen and 1 book cost 60, find each price. Show your steps.",
    "Describe how a bill becomes a law in India.",
]


def step(model, tokens, cache):
    """Feed tokens in one forward pass; return logits for the next token."""
    logits = model(mx.array([tokens]), cache=cache)[0, -1].astype(mx.float32)
    mx.eval(logits, [(c.keys, c.values) for c in cache])
    return logits


def snapshot(cache):
    """Copy the KV cache out of MLX into plain bytes, like sending it elsewhere."""
    out, size = [], 0
    for c in cache:
        layer = []
        for a in (c.keys[..., :c.offset, :], c.values[..., :c.offset, :]):
            raw = np.array(mx.contiguous(a).view(mx.uint8), copy=True)
            layer.append((raw, a.dtype))
            size += raw.nbytes
        out.append(layer)
    return out, size


def restore(model, snap):
    cache = make_prompt_cache(model)
    for c, layer in zip(cache, snap):
        c.keys, c.values = (mx.array(raw).view(dt) for raw, dt in layer)
        c.offset = c.keys.shape[2]
    mx.eval([(c.keys, c.values) for c in cache])
    return cache


def generate(model, prompt, n, eos, snap_at=()):
    """Normal greedy generation. Snapshots hold the state just before token k is fed."""
    cache = make_prompt_cache(model)
    logits = step(model, prompt, cache)
    toks, all_logits, snaps = [], [], {}
    while True:
        t = int(mx.argmax(logits))
        toks.append(t)
        all_logits.append(np.array(logits))
        if t in eos or len(toks) >= n:
            return toks, all_logits, snaps
        if len(toks) in snap_at:
            snaps[len(toks)] = snapshot(cache)
        logits = step(model, [t], cache)


def recover(method, model, prompt, done, snaps, ckpt):
    """Return (cache, logits for the next token) after a crash with `done` delivered."""
    k = len(done)
    if method == "rebuild":
        cache = make_prompt_cache(model)
        return cache, step(model, prompt + done, cache)
    if method == "replay":
        cache = make_prompt_cache(model)
        step(model, prompt, cache)
        missing = done
    elif method == "restore":
        cache = restore(model, snaps[k][0])
        missing = done[-1:]          # this token was sent but never fed back in
    else:
        cache = restore(model, snaps[ckpt][0])
        missing = done[ckpt - 1:]
    if method == "ckpt+rebuild":
        return cache, step(model, missing, cache)
    for t in missing:
        logits = step(model, [t], cache)
    return cache, logits


def compare(model, cache, logits, base, base_logits, k):
    """Continue until the end or the first different token."""
    diff = float(np.abs(np.array(logits) - base_logits[k]).max())
    for i in range(k, len(base)):
        t = int(mx.argmax(logits))
        if t != base[i]:
            top2 = np.sort(base_logits[i])[-2:]
            return False, i - k, diff, float(top2[1] - top2[0])
        if i + 1 < len(base):
            logits = step(model, [t], cache)
    return True, "", diff, ""


def wilson(x, n, z=1.96):
    p, d = x / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--crash-at", type=int, nargs="+", default=[40, 150])
    ap.add_argument("--ckpt-every", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    model, tok = load(args.model)
    dt = getattr(mx, args.dtype)
    model.update(tree_map(
        lambda a: a.astype(dt) if mx.issubdtype(a.dtype, mx.floating) else a, model.parameters()))
    mx.eval(model.parameters())
    eos = set(tok.eos_token_ids)
    prompts = PROMPTS[:3] if args.quick else PROMPTS
    methods = ["rebuild", "replay", "restore", "ckpt+replay", "ckpt+rebuild"]
    rows, t0 = [], time.time()

    def add(p, k, method, same, first, diff, margin, ms, mb):
        rows.append(dict(prompt=p, crash_at=k, method=method, same=int(same), tokens_until_change=first,
                         max_logit_diff=diff, top2_margin=margin, recovery_ms=ms, cache_mb=mb))

    for p, text in enumerate(prompts):
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        ckpt_of = {k: k // args.ckpt_every * args.ckpt_every for k in args.crash_at}
        if min(ckpt_of.values()) < 1:
            ap.error("--crash-at values must be at least --ckpt-every")
        want = set(args.crash_at) | set(ckpt_of.values())
        base, bl, snaps = generate(model, ids, args.max_tokens, eos, want)

        again, al, _ = generate(model, ids, args.max_tokens, eos)
        n = min(len(al), len(bl))
        add(p, "", "rerun", again == base, "",
            max(float(np.abs(al[i] - bl[i]).max()) for i in range(n)), "", "", "")

        for k in args.crash_at:
            if k >= len(base) - 8:      # answer finished before the crash
                continue
            for m in methods:
                s = time.perf_counter()
                cache, logits = recover(m, model, ids, base[:k], snaps, ckpt_of[k])
                ms = (time.perf_counter() - s) * 1000
                mb = {"restore": snaps[k][1], "ckpt+replay": snaps[ckpt_of[k]][1],
                      "ckpt+rebuild": snaps[ckpt_of[k]][1]}.get(m, 0) / 1e6
                add(p, k, m, *compare(model, cache, logits, base, bl, k), ms, mb)
        el = time.time() - t0
        print(f"prompt {p + 1}/{len(prompts)} done, about {el / (p + 1) * (len(prompts) - p - 1) / 60:.1f} min left",
              flush=True)

    out = f"results_{args.dtype}{'_quick' if args.quick else ''}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\n{args.model}  {args.dtype}\n")
    print(f"{'method':<13}{'crash at':>9}{'changed':>10}{'95% range':>13}{'max logit diff':>16}{'median ms':>11}{'cache MB':>10}")
    for m in ["rerun"] + methods:
        for k in ([""] if m == "rerun" else args.crash_at):
            r = [x for x in rows if x["method"] == m and x["crash_at"] == k]
            if not r:
                continue
            c = sum(1 - x["same"] for x in r)
            lo, hi = wilson(c, len(r))
            ms = "" if m == "rerun" else f"{statistics.median(x['recovery_ms'] for x in r):.0f}"
            mb = "" if m == "rerun" else f"{statistics.median(x['cache_mb'] for x in r):.1f}"
            print(f"{m:<13}{k:>9}{f'{c}/{len(r)}':>10}{f'{lo:.0%}-{hi:.0%}':>13}"
                  f"{max(x['max_logit_diff'] for x in r):>16.4g}{ms:>11}{mb:>10}")
    if any(not x["same"] for x in rows if x["method"] == "rerun"):
        print("\nWARNING: the control changed, so this setup is not repeatable. Ignore the other rows.")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
