# Revenant — Does an LLM's Answer Survive a Crash?

[![CI](https://github.com/sameer-sde/revenant/actions/workflows/ci.yml/badge.svg)](https://github.com/sameer-sde/revenant/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An LLM serving cluster, built from scratch, that keeps answering when its
workers die, and a study of whether the recovered answer is **the same answer**.

> **Status: phase 0, day 1.** The first experiment is written and tested. It has
> not been run on a real model yet, and the cluster is not built.

## Results at a glance

| | |
|---|---|
| **Does recovery change the answer?** | Not measured yet |
| **Methods under test** | 5, plus a no-crash control |
| **Tests** | 14, on a tiny random model, no download needed |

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
experiments/recovery_experiment.py   phase 0 experiment
tests/test_recovery.py               tests on a tiny random model
docs/DESIGN.md                       the question, the methods, the planned system
docs/RELATED_WORK.md                 what already exists
docs/ROADMAP.md                      phases and when each is done
docs/DEVLOG.md                       day-by-day progress
```

## Author

**Sameer Ahmed** · [GitHub](https://github.com/sameer-sde) · [Phantom](https://github.com/sameer-sde/phantom-kv)

MIT licensed.
