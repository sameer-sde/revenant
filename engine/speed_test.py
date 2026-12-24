"""How fast is the engine next to mlx-lm's own server?

    python engine/speed_test.py             about 20 minutes, on a cool machine
    python engine/speed_test.py --quick     about 4 minutes, only for a first look
    python engine/speed_test.py --answers   about 8 minutes, only the check of the answers

Both servers get the same model, questions and number of users, over HTTP. What this
does to be fair:

  - Every run starts a new server, because mlx-lm remembers prompts it has seen.
  - The order is A, B, B, A, because a laptop gets slower as it gets hot.
  - Speed is counted over the tokens that really came: mlx-lm stops at the end of an
    answer. The questions ask for long answers, and the table shows the shortest one.
  - "revenant, 1+ rows" runs without the rule that a batch has at least 6 rows. The
    difference is what exactness costs when there are few users.

The check of the answers asks every question three times, and compares the answers:

  - alone, by an engine that remembers nothing
  - by the same engine, but all questions at once
  - alone again, by an engine that may reuse the start of earlier prompts, which is what
    mlx-lm does unless told otherwise. This engine never does.

What stays unfair: mlx-lm also turns tokens into text, in Python. This engine sends
token ids, and leaves the text to the client.
"""
import argparse, json, statistics, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ["a lighthouse keeper", "a lost robot", "the first city on Mars", "a baker who cannot smell", "two rival clockmakers",
          "a river that runs backwards", "a dragon afraid of fire", "a train that never stops", "the last librarian",
          "a village without mirrors", "a chess game with a ghost", "a painter who sees sound", "an island that moves",
          "a detective cat", "a storm in a bottle"]
MLX, OURS, SMALL = "mlx-lm", "revenant", "revenant, 1+ rows"


def post(url, body):
    return urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(),
                                                         {"Content-Type": "application/json"}), timeout=300)


class Server:
    def __init__(self, engine, folder, args, remember=True):
        self.engine, self.reused = engine, 0
        if engine == MLX:
            self.url = f"http://127.0.0.1:{args.port}"
            command = [sys.executable, "-m", "mlx_lm", "server", "--model", str(folder), "--port", str(args.port),
                       "--log-level", "ERROR"] + ([] if remember else ["--prompt-cache-size", "0"])
            self.p = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            command = [str(ROOT / "engine/build/revenant_server"), "--model", str(folder), "--port", "0", "--dtype", args.dtype,
                       "--min-rows", "1" if engine == SMALL else "6"]
            self.p = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
            self.url = self.p.stdout.readline().split()[-1]
        end = time.time() + 120
        while True:
            try:
                return urllib.request.urlopen(self.url + "/health", timeout=5).close()
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if self.p.poll() is not None or time.time() > end:
                    self.stop()
                    raise SystemExit(f"{engine} did not start: {' '.join(command)}")
                time.sleep(0.1)

    def stop(self):
        self.p.kill()
        self.p.wait()

    def ask(self, question, tokens):
        """Send one question. Returns the answer, its prompt and answer length, and when each part came."""
        text, ids = question
        got, times, prompt, count = [], [], len(ids), 0
        if self.engine == MLX:
            body = dict(messages=[{"role": "user", "content": text}], max_tokens=tokens, temperature=0, stream=True,
                        stream_options=dict(include_usage=True))
            with post(self.url + "/v1/chat/completions", body) as res:
                for line in res:
                    if not line.startswith(b"data: {"):
                        continue
                    data = json.loads(line[6:])
                    if data.get("usage"):
                        prompt, count = data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"]
                        self.reused = data["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
                    for choice in data.get("choices", []):
                        if choice.get("delta", {}).get("content"):
                            got.append(choice["delta"]["content"])
                            times.append(time.time())
            return "".join(got), prompt, count, times
        with post(self.url + "/generate", dict(prompt=ids, max_tokens=tokens)) as res:
            for line in res:
                data = json.loads(line)
                if "token" in data:
                    got.append(data["token"])
                    times.append(time.time())
        return tuple(got), prompt, len(got), times


def one_run(engine, folder, questions, tokens, args):
    """Everyone asks at once. Returns what one user, and all of them together, saw."""
    server = Server(engine, folder, args)
    results, problems = [None] * len(questions), []
    try:
        server.ask(args.warm_up, 20)
        begin = time.time()

        def user(i):
            try:
                results[i] = server.ask(questions[i], tokens)
            except Exception as e:  # shown below: a thread cannot stop the program
                problems.append(f"{engine}: {type(e).__name__}: {e}")

        threads = [threading.Thread(target=user, args=(i,)) for i in range(len(questions))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        spent = time.time() - begin
    finally:
        server.stop()
    if problems or any(len(r[3]) < 2 for r in results):
        raise SystemExit("\n".join(problems) or f"{engine}: an answer was empty")
    for (_, ids), r in zip(questions, results):
        if r[1] != len(ids):
            raise SystemExit(f"{engine} read {r[1]} prompt tokens instead of {len(ids)}, so the work is not the same")
    return dict(
        step=statistics.median((r[3][-1] - r[3][0]) * 1000 / (r[2] - 1) for r in results),
        first=statistics.median(r[3][0] - begin for r in results),
        total=sum(r[2] for r in results) / spent,
        shortest=min(r[2] for r in results))


def check_answers(folder, questions, args):
    """What changes an answer: other users, or earlier conversations?"""
    def alone(server):
        got, reused = [], 0
        for q in questions:
            got.append(server.ask(q, args.max_tokens)[0])
            reused += server.reused > 0
        return got, reused

    n = len(questions)
    print(f"\nChecking the answers to {n} questions...", flush=True)
    rows = []
    for engine in (MLX, OURS):
        server = Server(engine, folder, args, remember=False)
        try:
            server.ask(args.warm_up, 20)
            want, reused = alone(server)
            if reused:
                raise SystemExit(f"{engine} reused a prompt although that is turned off")
            with ThreadPoolExecutor(n) as pool:
                together = [a for a, *_ in pool.map(lambda q: server.ask(q, args.max_tokens), questions)]
        finally:
            server.stop()
        server = Server(engine, folder, args)
        try:
            server.ask(args.warm_up, 20)
            later, reused = alone(server)
        finally:
            server.stop()
        changed = lambda got: sum(a != b for a, b in zip(want, got))
        rows.append((engine, changed(together), changed(later), reused))
    print(f"\nAnswers that were not the same as when asked alone, of {n}:\n")
    print(f"{'engine':<12}{f'next to {n - 1} others':>18}{'after other chats':>20}{'prompts partly reused':>24}")
    for engine, together, later, reused in rows:
        print(f"{engine:<12}{together:>18}{later:>20}{reused:>24}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="a name on Hugging Face, or a folder")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16", help="has to be the model's own")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--users", type=int, nargs="+", default=[1, 3, 6, 15])
    ap.add_argument("--rounds", type=int, default=4, help="runs of each kind")
    ap.add_argument("--rest", type=float, default=3, help="seconds between runs")
    ap.add_argument("--port", type=int, default=18080, help="for mlx-lm")
    ap.add_argument("--quick", action="store_true", help="1 user and 15 users, 2 rounds")
    ap.add_argument("--answers", action="store_true", help="only check the answers")
    args = ap.parse_args()
    if args.quick:
        args.users, args.rounds = [1, 15], 2
    if max(args.users) > len(TOPICS):
        ap.error(f"at most {len(TOPICS)} users")

    from huggingface_hub import hf_hub_download
    from mlx_lm.utils import load_tokenizer
    import mlx_lm

    folder = Path(args.model) if Path(args.model).is_dir() else Path(hf_hub_download(args.model, "config.json")).parent
    tok = load_tokenizer(folder)

    def question(text):
        x = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
        return text, list(x["input_ids"]) if hasattr(x, "keys") else list(x)

    args.warm_up = question("Say hello.")
    questions = [question(f"Write a very long and detailed story about {t}.") for t in TOPICS]

    if args.answers:
        return check_answers(folder, questions, args)

    seen = {}     # (engine, users) -> measurements
    plan = []
    for r in range(args.rounds):
        order = [(e, n) for n in args.users for e in ([MLX, OURS] + ([SMALL] if n < 6 else []))]
        plan += order if r % 2 == 0 else order[::-1]
    for i, (engine, n) in enumerate(plan):
        m = one_run(engine, folder, questions[:n], args.max_tokens, args)
        seen.setdefault((engine, n), []).append(m)
        print(f"run {i + 1:>2}/{len(plan)}  {n:>2} users  {engine:<18}{m['step']:6.1f} ms per token", flush=True)
        time.sleep(args.rest)

    print(f"\n{folder.name if Path(args.model).is_dir() else args.model}, {args.dtype}, mlx-lm {mlx_lm.__version__}, "
          f"up to {args.max_tokens} tokens each, median of {args.rounds} runs\n")
    print(f"{'users':<7}{'engine':<19}{'ms per token':>13}{'(min to max)':>17}{'first token':>13}{'all users':>14}{'shortest':>10}")
    for n in args.users:
        for engine in (MLX, OURS, SMALL):
            ms = seen.get((engine, n))
            if ms:
                mid = lambda k: statistics.median(m[k] for m in ms)
                steps = [m["step"] for m in ms]
                print(f"{n:<7}{engine:<19}{mid('step'):>13.1f}{f'({min(steps):.1f} to {max(steps):.1f})':>17}"
                      f"{mid('first'):>11.2f} s{mid('total'):>9.0f} t/s{min(m['shortest'] for m in ms):>10}")
    if not args.quick:
        check_answers(folder, questions, args)


if __name__ == "__main__":
    main()
