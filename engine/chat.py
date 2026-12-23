"""
Chat with the engine. Start revenant_server first, or the router with some workers.

  python engine/chat.py
  python engine/chat.py "Why is the sky blue?"
"""
import argparse, json, time, urllib.error, urllib.request

from huggingface_hub import hf_hub_download
from mlx_lm.utils import load_tokenizer
from pathlib import Path


def answer(url, tok, messages, max_tokens):
    """Stream one answer to the screen and return its text."""
    x = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    ids = list(x["input_ids"]) if hasattr(x, "keys") else list(x)
    stop = sorted(tok.eos_token_ids)
    body = json.dumps(dict(prompt=ids, max_tokens=max_tokens, stop=stop)).encode()
    start, first, tokens, shown = time.time(), None, [], ""
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/generate", body, {"Content-Type": "application/json"})) as r:
            for line in r:
                line = json.loads(line)
                if "error" in line:
                    raise SystemExit(f"\nserver: {line['error']}")
                if "token" not in line:  # only a sign of life
                    continue
                first = first or time.time()
                tokens.append(line["token"])
                text = tok.decode([t for t in tokens if t not in stop])
                if not text.endswith("\ufffd"):  # half of a character: wait for the rest
                    print(text[len(shown):], end="", flush=True)
                    shown = text
    except urllib.error.HTTPError as e:
        raise SystemExit(f"server: {json.load(e)['error']}")
    except urllib.error.URLError as e:
        raise SystemExit(f"cannot reach {url} ({e.reason}). Is revenant_server running?")
    if len(tokens) > 1:
        speed = (len(tokens) - 1) / (time.time() - first)
        print(f"\n[{len(tokens)} tokens, first after {first - start:.2f} s, then {speed:.0f} per second]")
    return shown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--where", action="store_true", help="print the model's folder and stop")
    args = ap.parse_args()
    folder = Path(args.model) if Path(args.model).is_dir() else Path(
        hf_hub_download(args.model, "config.json")).parent
    if args.where:
        print(folder)
        return
    tok = load_tokenizer(folder)
    if args.question:
        answer(args.url, tok, [{"role": "user", "content": args.question}], args.max_tokens)
        return
    print("Ask something. Ctrl + C to leave.")
    messages = []
    try:
        while True:
            text = input("\nyou: ").strip()
            if text:
                messages.append({"role": "user", "content": text})
                print("engine: ", end="")
                messages.append({"role": "assistant", "content": answer(args.url, tok, messages, args.max_tokens)})
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
