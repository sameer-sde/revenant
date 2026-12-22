# Revenant — Does an LLM's Answer Survive a Crash?

[![CI](https://github.com/sameer-sde/revenant/actions/workflows/ci.yml/badge.svg)](https://github.com/sameer-sde/revenant/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An LLM serving cluster, built from scratch, that keeps answering when its
workers die, and a study of whether the recovered answer is **the same answer**.

> **Status: phase 0.** The first experiment has been run on a real model, one
> request at a time. The cluster is not built yet.

## Results at a glance

| | |
|---|---|
| **One-pass recovery, BF16** | Changed **47 of 76** recovered answers |
| **One-by-one replay or restored cache, BF16** | Changed **0 of 114**, with identical logits |
| **Any method, FP32** | Changed **0 of 195** |
| **Methods under test** | 5, plus a no-crash control |
| **Tests** | 32, on a tiny random model, no download needed |

---

## Why this project

When an LLM server crashes mid-answer, the request's KV cache is lost. Another
worker can rebuild it and carry on, but it may build it **differently**: in one
pass instead of token by token. Floating-point rounding depends on that. If two
words are nearly tied, the recovered answer can take another path, with no error
to show for it.

| Problem | Why it is hard to see |
|---|---|
| **Silent** | The recovered text is fluent, so nothing looks wrong |
| **No reference** | A real crash leaves no uninterrupted answer to compare with |
| **A trade-off** | The safest methods copy the cache constantly, and that costs memory and network |

Fast recovery is already well studied. See [related work](docs/RELATED_WORK.md).

---

## How the experiment works

```mermaid
flowchart TD
    A["Generate the full answer<br/>(reference)"] --> C["Crash after k tokens"]
    A --> Z["Generate again<br/>(control, must match)"]
    C --> M1["rebuild"]
    C --> M2["replay"]
    C --> M3["restore"]
    C --> M4["ckpt+replay"]
    C --> M5["ckpt+rebuild"]
    M1 & M2 & M3 & M4 & M5 --> D{"Rest of the answer<br/>identical?"}
    D -->|yes| S["same"]
    D -->|no| X["record the first changed token,<br/>logit difference and cost"]
```

| Method | How the lost KV cache comes back |
|---|---|
| `rebuild` | Prompt and delivered tokens, in one pass |
| `replay` | Prompt in one pass, then delivered tokens one by one |
| `restore` | A full copy taken at the crash point |
| `ckpt+replay` | The last periodic copy, then missing tokens one by one |
| `ckpt+rebuild` | The last periodic copy, then missing tokens in one pass |

If the control ever changes, the setup is not repeatable and the script says to
ignore the other rows.

---

## Phase 0 results

Qwen2.5-1.5B-Instruct, greedy decoding, one request at a time, MacBook Air M4
(16 GB), mlx 0.33.0, mlx-lm 0.32.2. 20 prompts, up to 256 tokens, checkpoint
every 32 tokens. Answers that ended before a crash point are left out.

**Answers changed after recovery**

| Method | BF16, crash at 40 | BF16, crash at 150 | FP32, crash at 40 | FP32, crash at 150 |
|---|---|---|---|---|
| no crash (control) | 0/20 | | 0/20 | |
| `rebuild` | **15/20** | **7/18** | 0/20 | 0/19 |
| `ckpt+rebuild` | **16/20** | **9/18** | 0/20 | 0/19 |
| `replay` | 0/20 | 0/18 | 0/20 | 0/19 |
| `restore` | 0/20 | 0/18 | 0/20 | 0/19 |
| `ckpt+replay` | 0/20 | 0/18 | 0/20 | 0/19 |

**Median recovery time, BF16**

| Method | Crash at 40 | Crash at 150 | Same answer? |
|---|---|---|---|
| `restore` | 33 ms | 34 ms | yes |
| `ckpt+rebuild` | 37 ms | 59 ms | no |
| `rebuild` | 174 ms | 295 ms | no |
| `ckpt+replay` | 285 ms | 732 ms | yes |
| `replay` | 1361 ms | 4847 ms | yes |

- One-pass recovery shifted the next-token logits by up to 0.5 at BF16 and
  under 0.0001 at FP32. That fits rounding as the cause.
- FP32 made the shift too small to change any answer here. It did not remove it,
  and it doubled the size of the KV cache.

**What this does not show**

- "Changed" means different, not worse. Quality was not measured.
- Checkpoint times leave out the cost of making copies and sending them over a network.
- One small model, one machine and one request at a time. Both crash points use
  the same prompts, so the counts are not fully independent.
- Zero changes in 20 prompts does not mean it never happens.

Raw data: [results/](results/)

---

## Quick start

Needs Python 3.10+ and an Apple Silicon Mac. The first run downloads the model (about 3 GB).

```bash
git clone https://github.com/sameer-sde/revenant && cd revenant
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python experiments/recovery_experiment.py --quick          # 3 prompts, checks it works
python experiments/recovery_experiment.py                  # 20 prompts, BF16
python experiments/recovery_experiment.py --dtype float32  # the same at higher precision
```

Each run prints a table and saves every measurement to a CSV file.

## Testing

```bash
pip install pytest && pytest -q
```

The tests check that every method restores a cache of the right length, that the
next-token logits agree closely, that a saved cache comes back bit for bit, and
that a deliberately corrupted cache is noticed.

## Roadmap

| Phase | Status |
|---|---|
| 0. Does recovery change answers? | 🔨 In progress |
| 1. Engine: batching, paged KV, prefix cache | Planned |
| 2. Cluster: router, prefill and decode workers | Planned |
| 3. Recovery: survive `kill -9` | Planned |
| 4. Proof: simulated crashes under [Phantom](https://github.com/sameer-sde/phantom-kv) | Planned |
| 5. Study and paper | Planned |

Details in [docs/ROADMAP.md](docs/ROADMAP.md).

## Project structure

```
experiments/recovery_experiment.py   one request at a time
experiments/batch_experiment.py      recovery into a batch with other requests
results/                             raw phase 0 data and printed tables
tests/                               tests on a tiny random model
docs/DESIGN.md                       the question, the methods, the planned system
docs/RELATED_WORK.md                 what already exists
docs/ROADMAP.md                      phases and when each is done
docs/DEVLOG.md                       day-by-day progress
```

## Author

**Sameer Ahmed** · [GitHub](https://github.com/sameer-sde) · [Phantom](https://github.com/sameer-sde/phantom-kv)

MIT licensed.
