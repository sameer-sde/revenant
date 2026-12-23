"""Does the memory limit hold on a real model, without changing an answer?

    python engine/memory_test.py            about 3 minutes
    python engine/memory_test.py --limit 1.5

14 short chats are running when a long one arrives, and 5 more short ones come after
it. This runs twice: with plenty of memory, and with a limit that the long chat does
not fit under yet. It should then wait for some of the short ones to finish, nobody
who came later should get in before it, and every answer should stay the same.
"""
import argparse, json, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "router"))
from client import Refused, stream

QUESTIONS = ["Why is the sky blue?", "How does a refrigerator work?", "Who was Ada Lovelace?", "What is inflation?",
             "How do vaccines work?", "Why do cats purr?", "What causes tides?"]
LONG = 2000


class Server:
    def __init__(self, folder, dtype, limit):
        self.p = subprocess.Popen([str(ROOT / "engine/build/revenant_server"), "--model", str(folder), "--port", "0",
                                   "--dtype", dtype, "--memory-gb", str(limit)], stdout=subprocess.PIPE, text=True)
        self.url = self.p.stdout.readline().split()[-1]

    def health(self):
        return json.load(urllib.request.urlopen(self.url + "/health", timeout=30))


def run(server, shorts, long):
    """All answers, when each one started, and what the engine used."""
    jobs = shorts[:14] + [long] + shorts[14:]
    answers, first, sent = [[] for _ in jobs], [0.0] * len(jobs), [0.0] * len(jobs)
    problems, most, rises = [], 0, []

    def user(i):
        sent[i] = time.time()
        try:
            for token in stream(server.url, jobs[i], patience=600):
                first[i] = first[i] or time.time()
                answers[i].append(token)
        except (Refused, ConnectionError) as e:
            problems.append(f"chat {i}: {e}")

    # The weights are loaded when they are first used.
    list(stream(server.url, dict(prompt=[1, 2, 3], max_tokens=2)))
    now = server.health()
    model = now["memory"] - now["cache_bytes"]
    threads = [threading.Thread(target=user, args=(i,)) for i in range(len(jobs))]
    for t in threads[:14]:
        t.start()
    while not all(first[:14]) and not problems:
        time.sleep(0.02)
    for t in threads[14:]:
        t.start()
        time.sleep(0.2)  # so that they arrive in this order
    while any(t.is_alive() for t in threads):
        now = server.health()
        most = max(most, now["cache_bytes"])
        if not rises or now["peak_memory"] > rises[-1]["peak_memory"]:
            rises.append(now)
        time.sleep(0.05)
    if problems:
        raise SystemExit("\n".join(problems))
    return answers, [a - b for a, b in zip(first, sent)], first, most, server.health()["peak_memory"] - model, [
        (r["peak_memory"] - model, r["running"], r["rows"], r["cache_bytes"], bool(first[14])) for r in rises]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="a name on Hugging Face, or a folder")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--limit", type=float, default=1.2, help="GB")
    ap.add_argument("--plenty", type=float, default=6, help="GB")
    args = ap.parse_args()

    if Path(args.model).is_dir():
        folder = Path(args.model)
        ask = lambda text: [ord(c) % 190 for c in text]
        stop = []
    else:
        from huggingface_hub import hf_hub_download
        from mlx_lm.utils import load_tokenizer
        folder = Path(hf_hub_download(args.model, "config.json")).parent
        tok = load_tokenizer(folder)
        ask = lambda text: tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        stop = sorted(tok.eos_token_ids)
    # Different lengths, so that the short chats finish one after another.
    shorts = [dict(prompt=ask(f"{QUESTIONS[i % 7]} Use about {100 + 10 * i} words."), max_tokens=60 + 10 * i, stop=stop)
              for i in range(19)]
    text = "Summarize this list of notes.\n"
    while len(ask(text)) < LONG:
        n = text.count("\n")
        text += "".join(f"Note {n + i}: {QUESTIONS[(n + i) * 3 % 7]} Answered on day {(n + i) * 37 % 365}.\n" for i in range(5))
    long = dict(prompt=ask(text), max_tokens=100, stop=stop)

    results = []
    for limit in (args.plenty, args.limit):
        print(f"14 short chats, then one of {len(long['prompt'])} tokens, then 5 short ones. Limit {limit:g} GB...", flush=True)
        server = Server(folder, args.dtype, limit)
        try:
            results.append(run(server, shorts, long))
            if limit == args.limit:
                try:
                    list(stream(server.url, dict(prompt=(long["prompt"] * 2)[:3900], max_tokens=50)))
                    refusal = None
                except Refused as e:
                    refusal = str(e)
        finally:
            server.p.kill()
            server.p.wait()

    changed = sum(a != b for a, b in zip(results[0][0], results[1][0]))
    print(f"\n{'limit':<10}{'long chat waited':>18}{'cache, most':>14}{'peak beside model':>20}")
    for limit, (_, waits, _, most, peak, _) in zip((args.plenty, args.limit), results):
        print(f"{f'{limit:g} GB':<10}{f'{waits[14]:.1f} s':>18}{f'{most / 1e9:.2f} GB':>14}{f'{peak / 1e9:.2f} GB':>20}")
    first = results[1][2]
    overtaken = sum(t < first[14] for t in first[15:])
    under = results[1][3] <= args.limit * 1e9
    print(f"\nAnswers changed by the limit: {changed} of 20")
    print(f"Later chats that got in before the long one: {overtaken} of 5")
    print(f"A chat of 3900 tokens: {'refused, ' + repr(refusal) if refusal else 'NOT refused'}")
    under = under and results[1][4] <= args.limit * 1e9
    print(f"Memory really used stayed under the limit: {'yes' if under else 'NO'}")
    if not under:
        print("\nWhen the peak rose:")
        for peak, running, rows, cache, long_in in results[1][5][-8:]:
            print(f"  {peak / 1e9:.2f} GB with {running} running in {rows} rows, cache {cache / 1e9:.2f} GB, "
                  f"long chat {'in' if long_in else 'not in yet'}")
    ok = not changed and not overtaken and under and refusal and results[1][1][14] > results[0][1][14]
    print("\nThe limit holds, and nobody could tell from the words." if ok else "\nNOT as expected, see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
