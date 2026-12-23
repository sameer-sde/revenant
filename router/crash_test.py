"""
The real crash test: kill something in the middle of an answer and see if the user
notices.

Starts two workers and a router as separate processes. Every round, a few users
ask at the same time, something is lost, and each user's tokens are compared with
the answer they get when nothing goes wrong.

  kill -9    the process is gone, and its connections close
  freeze     SIGSTOP: the process is silent but its connections stay open. It
             wakes up later and carries on sending
  router     kill -9 for the router, which starts again after a second
  both       the router and a worker, at the same moment

Usage (after building the engine and the router):
  python router/crash_test.py --quick
  python router/crash_test.py
"""
import argparse, json, os, random, re, signal, statistics, subprocess, sys, tempfile, threading, time
import urllib.request
from pathlib import Path

from client import stream

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))


class Cluster:
    def __init__(self, model, dtype, silence, server, router, workers=2, copies=True):
        self.model, self.dtype, self.server = str(model), dtype, str(server)
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        self.workers, self.ports = [], []
        self.router = self.url = None
        try:
            for i in range(workers):
                self.workers.append(None)
                self.ports.append(0)
                self.start_worker(i)
            self.router_command = [str(router), "--silence", silence, f"--copies={str(copies).lower()}",
                                   "--workers", ",".join(f"http://127.0.0.1:{p}" for p in self.ports)]
            self.start_router()
            self.wait_until_up()
        except BaseException:
            self.stop()
            raise

    def _start(self, cmd):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.log, text=True)
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"{Path(cmd[0]).name} did not start. See {self.log.name}")
        return p, line.split()[-1]

    def start_router(self):
        address = self.url.removeprefix("http://") if self.url else "127.0.0.1:0"
        self.router, self.url = self._start(self.router_command + ["--listen", address])

    def start_worker(self, i):
        self.workers[i], url = self._start([self.server, "--model", self.model, "--dtype",
                                            self.dtype, "--port", str(self.ports[i])])
        self.ports[i] = int(url.split(":")[-1])

    def health(self):
        return json.load(urllib.request.urlopen(self.url + "/health", timeout=5))["workers"]

    def wait_until_up(self, seconds=60):
        end = time.time() + seconds
        while time.time() < end:
            if all(w["up"] and w["active"] == 0 for w in self.health()):
                return
            time.sleep(0.1)
        raise RuntimeError(f"the workers did not come up. See {self.log.name}")

    def stop(self):
        for p in [self.router, *self.workers]:
            if p and p.poll() is None:
                p.kill()
                p.wait()


def ask(url, job, tokens, times, problems, retries):
    """One user. Tokens and their arrival times are added as they come."""
    try:
        for token in stream(url, job, on_retry=lambda why, n: retries.append(n)):
            tokens.append(token)
            times.append(time.time())
    except Exception as e:
        problems.append(repr(e))


def one_round(cluster, jobs, how=None, after=0, victim=0):
    """Everyone asks at once. Something is lost once the first user has `after` tokens."""
    got = [([], [], [], []) for _ in jobs]
    threads = [threading.Thread(target=ask, args=(cluster.url, j, *g)) for j, g in zip(jobs, got)]
    for t in threads:
        t.start()
    hit = 0
    if how:
        while len(got[0][0]) < after and any(t.is_alive() for t in threads):
            time.sleep(0.002)
        active = [w["active"] for w in cluster.health()]
        hit = sum(active) if how in ("router", "both") else active[victim]
        if how in ("router", "both"):
            cluster.router.kill()
        if how in ("kill -9", "both"):
            cluster.workers[victim].kill()
        if how == "freeze":
            os.kill(cluster.workers[victim].pid, signal.SIGSTOP)
            time.sleep(cluster.freeze)
            os.kill(cluster.workers[victim].pid, signal.SIGCONT)
        if how in ("router", "both"):
            cluster.router.wait()
            time.sleep(1)
            cluster.start_router()
    for t in threads:
        t.join()
    if how in ("kill -9", "both"):
        cluster.workers[victim].wait()
        cluster.start_worker(victim)
    if how:
        cluster.wait_until_up()
    return got, hit


def real_prompts(model):
    """The model's folder, the prompts as tokens, and the tokens that end an answer."""
    from huggingface_hub import hf_hub_download
    from mlx_lm.utils import load_tokenizer
    from recovery_experiment import PROMPTS
    folder = Path(model) if Path(model).is_dir() else Path(
        hf_hub_download(model, "config.json", local_files_only=True)).parent
    tok, prompts = load_tokenizer(folder), []
    for text in PROMPTS:
        x = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
        prompts.append(list(x["input_ids"]) if hasattr(x, "keys") else list(x))
    return folder, prompts, sorted(tok.eos_token_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--users", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=10, help="rounds of each kind")
    ap.add_argument("--silence", type=float, default=5, help="seconds before the router gives up on a silent worker")
    ap.add_argument("--freeze", type=float, default=7, help="seconds a frozen worker stays frozen")
    kinds = ["kill -9", "freeze", "router", "both"]
    ap.add_argument("--lose", nargs="+", choices=kinds, default=kinds, help="what to lose")
    ap.add_argument("--no-copies", action="store_true", help="recover by replaying everything")
    ap.add_argument("--jobs", type=Path, help="JSON file with token prompts, instead of real ones")
    ap.add_argument("--server", type=Path, default=ROOT / "engine/build/revenant_server")
    ap.add_argument("--router", type=Path, default=ROOT / "router/router")
    ap.add_argument("--quick", action="store_true", help="2 rounds of each kind")
    args = ap.parse_args()
    rounds = 2 if args.quick else args.rounds
    for program in (args.server, args.router):
        if not program.exists():
            ap.error(f"{program} not found. Build it first: see router/README.md")

    if args.jobs:
        folder, prompts, stop = args.model, json.loads(args.jobs.read_text()), []
    else:
        folder, prompts, stop = real_prompts(args.model)

    rng, results = random.Random(0), {how: [] for how in args.lose}
    speeds = []
    cluster = Cluster(folder, args.dtype, f"{args.silence}s", args.server, args.router, copies=not args.no_copies)
    cluster.freeze = args.freeze
    try:
        for r in range(rounds):
            jobs = [dict(prompt=prompts[(r * args.users + i) % len(prompts)], max_tokens=args.max_tokens, stop=stop)
                    for i in range(args.users)]
            calm, _ = one_round(cluster, jobs)
            if any(g[2] for g in calm):
                raise RuntimeError(f"a round without a crash failed: {[g[2] for g in calm if g[2]]}")
            speeds += [(t[-1] - t[0]) * 1000 / (len(t) - 1) for _, t, *_ in calm if len(t) > 1]
            for how in results:
                after = rng.randint(5, args.max_tokens * 2 // 3)
                got, hit = one_round(cluster, jobs, how, after, victim=rng.randrange(2))
                for (want, *_), (tokens, times, problems, retries) in zip(calm, got):
                    gap = max((b - a for a, b in zip(times, times[1:])), default=0)
                    results[how].append(dict(same=tokens == want, ended=not problems, gap=gap, asked_again=len(retries)))
                bad = sum(not x["same"] for x in results[how][-len(jobs):])
                print(f"round {r + 1}/{rounds}  {how:<8} after {after:>3} tokens, {hit} answers cut off, "
                      f"{bad} of {len(jobs)} changed", flush=True)
        cluster.log.flush()
        log = Path(cluster.log.name).read_text()
    finally:
        cluster.stop()

    lost = len(re.findall(r"request \d+: lost", log))
    waits = [int(x) for x in re.findall(r"continued after (\d+) ms", log)]
    print(f"\n{args.users} users at a time, 2 workers, {args.dtype}, {'no copies' if args.no_copies else 'copies every 32 tokens'}\n")
    print(f"{'lost':<16}{'answers':>9}{'changed':>9}{'failed':>8}{'longest pause, median':>24}{'worst':>9}")
    for how, r in results.items():
        gaps = [x["gap"] for x in r]
        print(f"{how:<16}{len(r):>9}{sum(not x['same'] for x in r):>9}{sum(not x['ended'] for x in r):>8}"
              f"{statistics.median(gaps):>22.2f} s{max(gaps):>7.2f} s")
    print(f"\nWithout a crash: {statistics.median(speeds):.1f} ms per token (median).")
    again = sum(x["asked_again"] > 0 for x in results.get("router", []) + results.get("both", []))
    if again:
        print(f"{again} answers lost their router, and their users asked again.")
    print(f"{lost} answers lost their worker and moved to another one."
          + (f" New tokens came {statistics.median(waits):.0f} ms after that (median)." if waits else ""))
    ok = lost + again > 0 and all(x["same"] and x["ended"] for r in results.values() for x in r)
    print("No user could tell from the words." if ok else f"NOT exact. The log is {cluster.log.name}")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
