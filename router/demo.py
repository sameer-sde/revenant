"""
See an answer survive a crash, in one window.

Starts two workers and a router, asks a question, and kills the worker that is
answering with kill -9. The other worker finishes the answer. Then the same
question is asked again without a crash, and the two answers are compared.

With --crash router, the router is killed instead, and started again.

Usage (after building the engine and the router):
  python router/demo.py
  python router/demo.py "Explain how rainbows form" --kill-after 80
"""
import argparse, re, sys, time
from pathlib import Path

from client import stream
from crash_test import ROOT, Cluster

BLUE, GREEN, RED, DIM, END = ("\033[96m", "\033[92m", "\033[1;91m", "\033[2m", "\033[0m") if sys.stdout.isatty() else [""] * 5


def say(text):
    print(text, end="", flush=True)


def main():
    from huggingface_hub import hf_hub_download
    from mlx_lm.utils import load_tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="Write a long story about a lighthouse keeper.")
    ap.add_argument("--crash", choices=["worker", "router"], default="worker")
    ap.add_argument("--kill-after", type=int, default=100, help="tokens")
    ap.add_argument("--max-tokens", type=int, default=250)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--server", type=Path, default=ROOT / "engine/build/revenant_server")
    ap.add_argument("--router", type=Path, default=ROOT / "router/router")
    args = ap.parse_args()
    folder = Path(args.model) if Path(args.model).is_dir() else Path(
        hf_hub_download(args.model, "config.json", local_files_only=True)).parent
    tok = load_tokenizer(folder)
    x = tok.apply_chat_template([{"role": "user", "content": args.question}], add_generation_prompt=True, tokenize=True)
    stop = sorted(tok.eos_token_ids)
    job = dict(prompt=list(x["input_ids"]) if hasattr(x, "keys") else list(x), max_tokens=args.max_tokens, stop=stop)

    say(f"{DIM}Starting two workers and a router...{END}\n")
    cluster = Cluster(folder, args.dtype, "5s", args.server, args.router)
    try:
        for i, p in enumerate(cluster.workers):
            say(f"{DIM}  worker {i + 1}: process {p.pid}{END}\n")
        say(f"{DIM}  router:   process {cluster.router.pid}{END}\n")
        say(f"\nyou: {args.question}\n\n{BLUE}")

        tokens, shown, victim, killed, moved = [], "", None, None, None
        for token in stream(cluster.url, job):
            if killed and moved is None and args.crash == "router":
                # Tokens the client had already read can still come first.
                if len(tokens) > args.kill_after or time.time() - killed > 1:
                    moved = time.time() - killed
                    say(f"\n{GREEN}>>> a new router goes on after {moved:.1f} s\n\n")
            elif victim is not None and moved is None:
                # The router's log says where the answer moved. A token can still have
                # been on its way from the old worker, so do not guess from the time.
                m = re.search(r"attempt 2 on \S+ accepted through token (\d+)", Path(cluster.log.name).read_text())
                if m and len(tokens) >= int(m[1]):
                    moved = time.time() - killed
                    say(f"\n{GREEN}>>> worker {2 - victim} continues after {moved:.1f} s\n\n")
            tokens.append(token)
            text = tok.decode([t for t in tokens if t not in stop])
            if not text.endswith("\ufffd"):  # half of a character: wait for the rest
                say(text[len(shown):])
                shown = text
            if len(tokens) == args.kill_after:
                if args.crash == "router":
                    process, name = cluster.router, "the router"
                else:
                    victim = next(i for i, w in enumerate(cluster.health()) if w["active"])
                    process, name = cluster.workers[victim], f"worker {victim + 1}"
                process.kill()
                killed = time.time()
                say(f"\n\n{RED}>>> kill -9 {process.pid}   ({name}, after {len(tokens)} tokens){END}")
                if args.crash == "router":
                    process.wait()
                    time.sleep(1)
                    cluster.start_router()
        say(f"{END}\n\n")
        if moved is None:
            raise SystemExit("The answer ended before the crash could show. Try a smaller --kill-after.")

        say(f"{DIM}Asking again, without a crash, to compare...{END}\n")
        calm = list(stream(cluster.url, job))
        same = calm == tokens
        first = next((i for i, (a, b) in enumerate(zip(tokens, calm)) if a != b), min(len(tokens), len(calm)))
        say(f"{GREEN}Identical: all {len(tokens)} tokens are the same.{END}\n" if same else
            f"{RED}DIFFERENT from token {first + 1} on.{END}\n")
        sys.exit(not same)
    finally:
        cluster.stop()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(END)
