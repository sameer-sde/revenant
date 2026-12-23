"""
Do cache copies slow down normal answers?

Comparing two separate runs is not fair on a laptop: the second one starts with a
hotter machine. This alternates, in the order off, on, on, off, so that slow drift
hits both sides equally. Nothing is killed.

Usage (after building the engine and the router):
  python router/copy_cost.py
"""
import argparse, json, statistics, time
from pathlib import Path

from crash_test import ROOT, Cluster, one_round, real_prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--users", type=int, default=6)
    ap.add_argument("--blocks", type=int, default=3, help="how often to repeat off, on, on, off")
    ap.add_argument("--jobs", type=Path, help="JSON file with token prompts, instead of real ones")
    ap.add_argument("--server", type=Path, default=ROOT / "engine/build/revenant_server")
    ap.add_argument("--router", type=Path, default=ROOT / "router/router")
    args = ap.parse_args()
    folder, prompts, _ = (args.model, json.loads(args.jobs.read_text()), []) if args.jobs else real_prompts(args.model)
    # No stop tokens, so every run does exactly the same amount of work.
    jobs = [dict(prompt=p, max_tokens=args.max_tokens, stop=[]) for p in prompts[:args.users]]

    speed, answers = {False: [], True: []}, []
    for i, copies in enumerate([False] + [False, True, True, False] * args.blocks):
        cluster = Cluster(folder, args.dtype, "5s", args.server, args.router, copies=copies)
        try:
            got, _ = one_round(cluster, jobs)
            time.sleep(0.5)
        finally:
            cluster.stop()
        if any(p for _, _, p in got):
            raise SystemExit(f"a request failed: {[p for _, _, p in got if p]}")
        answers.append([t for t, _, _ in got])
        ms = statistics.median((t[-1] - t[0]) * 1000 / (len(t) - 1) for _, t, _ in got)
        name = "copies" if copies else "none"
        if i == 0:
            print(f"warm-up: {ms:.1f} ms per token, not counted", flush=True)
            continue
        speed[copies].append(ms)
        print(f"run {i:>2}/{4 * args.blocks}  {name:<7} {ms:6.1f} ms per token", flush=True)

    print(f"\n{args.users} users, 2 workers, {args.dtype}, {args.max_tokens} tokens each\n")
    for copies, ms in speed.items():
        print(f"{'copies every 32 tokens' if copies else 'no copies':<24}{statistics.median(ms):6.1f} ms per token"
              f"  ({min(ms):.1f} to {max(ms):.1f})")
    # Compare neighbours: each pair ran one right after the other.
    pairs = [on / off - 1 for off, on in zip(speed[False], speed[True])]
    print(f"\nWith copies, answers were {statistics.median(pairs):+.1%} slower (median of {len(pairs)} pairs, "
          f"{min(pairs):+.1%} to {max(pairs):+.1%}).")
    print("Answers were the same in every run." if all(a == answers[0] for a in answers) else "ANSWERS DIFFERED.")


if __name__ == "__main__":
    main()
