"""
Does the same thing happen on an NVIDIA GPU, with PyTorch?

Phase 0 and the engine only ran on an Apple M4 with MLX. This asks the same questions
again on other hardware, with another library:

  1. Which batches give a request the same scores, bit for bit?
  2. After a crash, which ways to rebuild its cache keep the answer?

The layout is the engine's: every request starts at position 0 of its own row, unused
space at the end is masked, and prompts are read alone, in one pass. The model is
written out below, because libraries pad on the left and would not allow this.

Usage, on a free Google Colab GPU (about 15 minutes):
  !git clone https://github.com/sameer-sde/revenant
  !python revenant/experiments/nvidia_experiment.py
"""
import argparse, json, platform, time
from pathlib import Path

import torch
import torch.nn.functional as F

PROMPTS = [
    "Explain how a refrigerator works.",
    "Write a short story about a lighthouse keeper who finds a map.",
    "Write a Python function that merges two sorted lists, then explain it.",
    "What are the main causes of inflation?",
    "Describe the water cycle to a ten-year-old.",
    "Compare TCP and UDP and say when to use each.",
    "Plan a three-day trip to Hyderabad.",
    "What is a hash table and how does it handle collisions?",
    "Give me a recipe for vegetable biryani.",
    "How do vaccines train the immune system?",
]
CAPACITY = 512  # tokens that fit in a row


class Model:
    """Qwen2, from its weights."""

    def __init__(self, folder, dtype, device):
        from safetensors.torch import load_file
        self.c = c = json.loads((Path(folder) / "config.json").read_text())
        self.w = {}
        for f in sorted(Path(folder).glob("*.safetensors")):
            self.w |= {k: v.to(device, dtype) for k, v in load_file(f).items()}
        self.dtype, self.device = dtype, device
        self.layers, self.heads, self.kv = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.dim = c["hidden_size"] // self.heads
        self.eps = c["rms_norm_eps"]
        theta = c.get("rope_theta") or c.get("rope_parameters", {}).get("rope_theta", 10000.0)
        self.freq = 1.0 / theta ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim)

    def linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def norm(self, x, name):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.w[name + ".weight"] * y.to(x.dtype)

    def turn(self, x, at):
        """Rotary position embedding. at: [rows, tokens]"""
        a = at[:, None, :, None].float() * self.freq
        a = torch.cat([a, a], -1)
        half = torch.cat([-x[..., self.dim // 2:], x[..., :self.dim // 2]], -1)
        return x * a.cos().to(x.dtype) + half * a.sin().to(x.dtype)

    def forward(self, tokens, at, store, mask):
        """store(layer, k, v) keeps the new entries and returns everything to look at."""
        n, m = tokens.shape
        x = F.embedding(tokens, self.w["model.embed_tokens.weight"])
        for i in range(self.layers):
            p = f"model.layers.{i}."
            h = self.norm(x, p + "input_layernorm")
            q, k, v = (self.linear(h, p + f"self_attn.{s}_proj").view(n, m, -1, self.dim).transpose(1, 2) for s in "qkv")
            k, v = store(i, self.turn(k, at), v)
            k, v = (t.repeat_interleave(self.heads // self.kv, 1) for t in (k, v))
            h = F.scaled_dot_product_attention(self.turn(q, at), k, v, attn_mask=mask)
            x = x + self.linear(h.transpose(1, 2).reshape(n, m, -1), p + "self_attn.o_proj")
            h = self.norm(x, p + "post_attention_layernorm")
            x = x + self.linear(F.silu(self.linear(h, p + "mlp.gate_proj")) * self.linear(h, p + "mlp.up_proj"), p + "mlp.down_proj")
        x = self.norm(x, "model.norm")[:, -1:]
        return F.linear(x, self.w.get("lm_head.weight", self.w["model.embed_tokens.weight"]))[:, 0].float()

    def read(self, tokens):
        """One request alone, in one pass. Returns its cache and the last scores."""
        cache = []
        m = len(tokens)
        mask = torch.ones(m, m, dtype=torch.bool, device=self.device).tril()[None, None]

        def store(_, k, v):
            cache.append((k[0].clone(), v[0].clone()))
            return k, v

        scores = self.forward(torch.tensor([tokens], device=self.device), torch.arange(m, device=self.device)[None], store, mask)
        return cache, scores[0]


class Batch:
    """Rows of requests. `fixed` always looks at the whole row, otherwise only as far as
    the longest request reaches, which is what the engine does."""

    def __init__(self, model, rows, fixed):
        self.m, self.fixed = model, fixed
        size = (rows, model.kv, CAPACITY, model.dim)
        self.k = [torch.zeros(size, dtype=model.dtype, device=model.device) for _ in range(model.layers)]
        self.v = [torch.zeros_like(k) for k in self.k]
        self.length = [0] * rows
        self.busy = [False] * rows

    def put(self, row, cache):
        for i, (k, v) in enumerate(cache):
            self.k[i][row, :, :k.shape[1]], self.v[i][row, :, :k.shape[1]] = k, v
        self.length[row], self.busy[row] = cache[0][0].shape[1], True

    def copy(self, row):
        n = self.length[row]
        return [(k[row, :, :n].clone(), v[row, :, :n].clone()) for k, v in zip(self.k, self.v)]

    def step(self, tokens):
        rows = torch.arange(len(tokens), device=self.m.device)
        at = torch.tensor(self.length, device=self.m.device)
        seen = CAPACITY if self.fixed else max(self.length) + 1
        mask = (torch.arange(seen, device=self.m.device)[None] <= at[:, None])[:, None, None]

        def store(i, k, v):
            self.k[i][rows, :, at], self.v[i][rows, :, at] = k[:, :, 0], v[:, :, 0]
            return self.k[i][:, :, :seen], self.v[i][:, :, :seen]

        scores = self.m.forward(torch.tensor(tokens, device=self.m.device)[:, None], at[:, None], store, mask)
        # Spare rows start over every time, like in the engine.
        self.length = [n + 1 if b else 0 for n, b in zip(self.length, self.busy)]
        return scores


class Others:
    """Requests that keep a batch busy. They are never compared."""

    def __init__(self, model, prompts, answers):
        self.model, self.prompts, self.answers = model, prompts, answers

    def fill(self, batch, row, pick, progress):
        p, a = self.prompts[pick], self.answers[pick]
        batch.put(row, self.model.read(p + a[:progress])[0])


def follow(batch, row, token, n, others=0):
    """Continue the request in `row` for n tokens. Returns the tokens and all scores."""
    tokens, scores = [], []
    for _ in range(n):
        feed = [others] * len(batch.length)
        feed[row] = token
        s = batch.step(feed)[row]
        token = int(s.argmax())
        tokens.append(token)
        scores.append(s)
    return tokens, torch.stack(scores) if scores else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="a name on Hugging Face, or a folder")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], help="default: BF16 if the GPU has it, else FP16")
    ap.add_argument("--tokens", type=int, default=128, help="length of an answer")
    ap.add_argument("--out", type=Path, default=Path("nvidia_results.txt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # The T4 only emulates BF16, so there FP16 is what people really use.
        native = torch.cuda.get_device_capability()[0] >= 8
        name, dtype = torch.cuda.get_device_name(), args.dtype or ("bfloat16" if native else "float16")
    else:
        name, dtype = f"CPU ({platform.machine()})", args.dtype or "float32"
    if Path(args.model).is_dir():
        folder = args.model
    else:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(args.model, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    log = []

    def say(text=""):
        print(text, flush=True)
        log.append(text)

    say(f"{name}, PyTorch {torch.__version__}, {dtype}, {args.model}")
    with torch.inference_mode():
        run(Model(folder, getattr(torch, dtype), device), tok, args, say)
    args.out.write_text("\n".join(log) + "\n")
    print(f"\nSaved in {args.out}")


def run(model, tok, args, say):
    start = time.time()
    prompts = []
    for text in PROMPTS:
        x = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        prompts.append(tok.encode(x, add_special_tokens=False))

    def home(p, rows, fixed, n):
        """The answer without a crash, next to spare rows."""
        b = Batch(model, rows, fixed)
        cache, s = model.read(p)
        b.put(0, cache)
        first = int(s.argmax())
        tokens, scores = follow(b, 0, first, n - 1)
        return [first] + tokens, scores

    rows = 8
    answers = [home(p, rows, True, args.tokens)[0] for p in prompts]
    if not all(torch.isfinite(home(p, rows, True, 8)[1]).all() for p in prompts[:3]):
        raise SystemExit("the scores are not finite: this model does not work with this number format")
    say(f"first answer: {tok.decode(answers[0])[:150]!r}")
    others = Others(model, prompts, answers)

    # 1. The same request, the same tokens, in different batches. Are the scores equal?
    say("\n1. Which batches give the same scores? 24 steps each, compared with 8 rows.\n")
    steps = 24

    def scores_in(i, n, fixed, row=0, busy=False, long=False):
        b = Batch(model, n, fixed)
        b.put(row, model.read(prompts[i])[0])
        if busy:
            for r in range(n):
                if r != row:
                    others.fill(b, r, (i + 1 + r) % len(prompts), 10 + 7 * r + (60 if long else 0))
        out = []
        for t in answers[i][:steps]:
            feed = [0] * n
            feed[row] = t
            out.append(b.step(feed)[row])
        return torch.stack(out)

    asked = range(0, len(prompts), 2)
    groups = {}
    for fixed in (False, True):
        base = {i: scores_in(i, rows, fixed) for i in asked}
        kinds = [(f"{n} rows", dict(n=n)) for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 32)]
        kinds += [("8 rows, another row", dict(n=8, row=5)), ("8 rows, busy", dict(n=8, busy=True)),
                  ("8 rows, busy with longer ones", dict(n=8, busy=True, long=True))]
        for label, how in kinds:
            diffs = [float((scores_in(i, fixed=fixed, **how) - base[i]).abs().max()) for i in asked]
            groups[label, fixed] = (sum(d == 0 for d in diffs), max(diffs))
    say(f"{'batch':<32}{'row as long as needed':>24}{'row always full length':>26}")
    for label, _ in kinds:
        cells = [f"{groups[label, f][0]} of {len(asked)}, {groups[label, f][1]:.1e}" for f in (False, True)]
        say(f"{label:<32}{cells[0]:>24}{cells[1]:>26}")
    say("(requests with identical scores, and the largest difference)")

    # 2. A crash. The answer moves to a batch with other requests in it.
    say(f"\n2. After a crash, how many answers change? {len(prompts)} prompts, lost after 2 places each.\n")
    wants = {(f, i): home(p, rows, f, args.tokens)[0] for f in (False, True) for i, p in enumerate(prompts)}
    lost_after = [args.tokens // 4, args.tokens // 2 + 5]
    say(f"{'cache rebuilt by':<30}{'into':<22}{'as needed':>12}{'full length':>14}")
    plan = [("nothing lost", "8 rows, busy", 8), ("one pass over everything", "8 rows, busy", 8), ("one token at a time", "8 rows, busy", 8),
            ("an exact copy", "8 rows, busy", 8), ("one token at a time", "3 rows, busy", 3), ("one token at a time", "1 row", 1)]
    for how, into, n in plan:
        changed = {}
        places = lost_after[:1] if how == "nothing lost" else lost_after
        for fixed in (False, True):
            changed[fixed] = 0
            for i, p in enumerate(prompts):
                want = wants[fixed, i]
                for k in places:
                    have = want[:k]
                    b = Batch(model, n, fixed)
                    row = min(2, n - 1)
                    for r in range(n):
                        if r != row:
                            others.fill(b, r, (i + 1 + r) % len(prompts), 5 + 9 * r)
                    if how == "nothing lost":
                        b.put(row, model.read(p)[0])
                        got = follow(b, row, want[0], args.tokens - 1)[0]
                        changed[fixed] += [want[0]] + got != want
                        continue
                    if how == "one pass over everything":
                        b.put(row, model.read(p + have[:-1])[0])
                    else:
                        # What the engine does, here or on the worker that made the copy.
                        source = b if how == "one token at a time" else Batch(model, rows, fixed)
                        source.put(row, model.read(p)[0])
                        for t in have[:-1]:
                            feed = [0] * len(source.length)
                            feed[row] = t
                            source.step(feed)
                        if source is not b:
                            b.put(row, source.copy(row))
                    got = follow(b, row, have[-1], args.tokens - k)[0]
                    changed[fixed] += have + got != want
        total = len(prompts) * len(places)
        say(f"{how:<30}{into:<22}{f'{changed[False]} of {total}':>12}{f'{changed[True]} of {total}':>14}")
    say(f"\n{(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
