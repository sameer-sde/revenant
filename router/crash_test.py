"""
The real crash test: kill a worker in the middle of an answer and see if the
user notices.

Starts two workers and a router as separate processes. Every round, a few users
ask at the same time, one worker is lost, and each user's tokens are compared
with the answer they get when nothing goes wrong.

  kill -9    the process is gone, and its connections close
  freeze     SIGSTOP: the process is silent but its connections stay open. It
             wakes up later and carries on sending

Usage (after building the engine and the router):
  python router/crash_test.py --quick
  python router/crash_test.py
"""
import argparse, json, os, random, re, signal, statistics, subprocess, sys, tempfile, threading, time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))


class Cluster:
    def __init__(self, model, dtype, silence, server, router, workers=2, copies=True):
        self.model, self.dtype, self.server = str(model), dtype, str(server)
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        self.workers, self.ports = [], []
        self.router = None
        try:
            for i in range(workers):
                self.workers.append(None)
                self.ports.append(0)
                self.start_worker(i)
            self.router, self.url = self._start([str(router), "--listen", "127.0.0.1:0", "--silence", silence, f"--copies={str(copies).lower()}",
                                                 "--workers", ",".join(f"http://127.0.0.1:{p}" for p in self.ports)])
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


def ask(url, job, tokens, times, problems):
    """One user. Tokens and their arrival times are added as they come."""
    try:
        body = json.dumps(job).encode()
        with urllib.request.urlopen(urllib.request.Request(url + "/generate", body, {"Content-Type": "application/json"}), timeout=300) as r:
            done = False
            for text in r:
                x = json.loads(text)
                if "error" in x:
                    problems.append(x["error"])
                    return
                if "token" in x:
                    tokens.append(x["token"])
                    times.append(time.time())
                    done = x.get("done", False)
            if not done:
                problems.append("the answer stopped without an end")
    except Exception as e:
        problems.append(repr(e))


def one_round(cluster, jobs, how=None, after=0, victim=0):
    """Everyone asks at once. Lose a worker once the first user has `after` tokens."""
    got = [([], [], []) for _ in jobs]
    threads = [threading.Thread(target=ask, args=(cluster.url, j, *g)) for j, g in zip(jobs, got)]
    for t in threads:
        t.start()
    hit = 0
    if how:
        while len(got[0][0]) < after and any(t.is_alive() for t in threads):
            time.sleep(0.002)
        hit = next(w["active"] for i, w in enumerate(cluster.health()) if i == victim)
        os.kill(cluster.workers[victim].pid, signal.SIGKILL if how == "kill -9" else signal.SIGSTOP)
    if how == "freeze":
        time.sleep(cluster.freeze)
        os.kill(cluster.workers[victim].pid, signal.SIGCONT)
    for t in threads:
        t.join()
    if how == "kill -9":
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

    rng, results = random.Random(0), {"kill -9": [], "freeze": []}
    speeds = []
    cluster = Cluster(folder, args.dtype, f"{args.silence}s", args.server, args.router, copies=not args.no_copies)
    cluster.freeze = args.freeze
    try:
        for r in range(rounds):
            jobs = [dict(prompt=prompts[(r * args.users + i) % len(prompts)], max_tokens=args.max_tokens, stop=stop)
                    for i in range(args.users)]
            calm, _ = one_round(cluster, jobs)
            if any(p for _, _, p in calm):
                raise RuntimeError(f"a round without a crash failed: {[p for _, _, p in calm if p]}")
            speeds += [(t[-1] - t[0]) * 1000 / (len(t) - 1) for _, t, _ in calm if len(t) > 1]
            for how in results:
                after = rng.randint(5, args.max_tokens * 2 // 3)
                got, hit = one_round(cluster, jobs, how, after, victim=rng.randrange(2))
                for (want, _, _), (tokens, times, problems) in zip(calm, got):
                    gap = max((b - a for a, b in zip(times, times[1:])), default=0)
                    results[how].append(dict(same=tokens == want, ended=not problems, gap=gap))
                bad = sum(not x["same"] for x in results[how][-len(jobs):])
                print(f"round {r + 1}/{rounds}  {how:<8} after {after:>3} tokens, {hit} answers moved, "
                      f"{bad} of {len(jobs)} changed", flush=True)
        cluster.log.flush()
        log = Path(cluster.log.name).read_text()
    finally:
        cluster.stop()

    lost = len(re.findall(r"request \d+: lost", log))
    waits = [int(x) for x in re.findall(r"continued after (\d+) ms", log)]
    print(f"\n{args.users} users at a time, 2 workers, {args.dtype}, {'no copies' if args.no_copies else 'copies every 32 tokens'}\n")
    print(f"{'worker lost by':<16}{'answers':>9}{'changed':>9}{'failed':>8}{'longest pause, median':>24}{'worst':>9}")
    for how, r in results.items():
        gaps = [x["gap"] for x in r]
        print(f"{how:<16}{len(r):>9}{sum(not x['same'] for x in r):>9}{sum(not x['ended'] for x in r):>8}"
              f"{statistics.median(gaps):>22.2f} s{max(gaps):>7.2f} s")
    print(f"\nWithout a crash: {statistics.median(speeds):.1f} ms per token (median).")
    print(f"{lost} answers lost their worker and moved to another one."
          + (f" New tokens came {statistics.median(waits):.0f} ms after that (median)." if waits else ""))
    ok = lost > 0 and all(x["same"] and x["ended"] for r in results.values() for x in r)
    print("No user could tell from the words." if ok else f"NOT exact. The log is {cluster.log.name}")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
