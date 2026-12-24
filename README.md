# Revenant — Does an LLM's Answer Survive a Crash?

[![CI](https://github.com/sameer-sde/revenant/actions/workflows/ci.yml/badge.svg)](https://github.com/sameer-sde/revenant/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An LLM serving cluster, built from scratch, that keeps answering when its
workers or its router die, and a study of whether the recovered answer is **the same answer**.

![An answer survives kill -9: worker 1 is killed after 100 tokens, worker 2 continues 0.5 seconds later, and all 250 tokens match an answer without a crash](docs/demo.gif)

**Paper (PDF, draft):** [A Crashed LLM Answer Can Be Continued Exactly if the Shape of the Computation Is Kept](docs/paper/revenant.pdf)

*Real processes, real time: worker 1 dies in the middle of a sentence and worker 2 finishes
it, word for word. Try it with [`python router/demo.py`](router/README.md).*

> **Status:** the experiments are done, and a C++ engine and a Go router keep answers exact
> when a worker is killed or frozen, or when the router itself is killed. The phase 0
> results below used simulated crashes.

## Results at a glance

| | |
|---|---|
| **Workers and the router really killed or frozen, BF16** | **180** answers cut off, **0** changed |
| **The pause, for answers of up to 400 tokens** | 7.7 s by replaying everything, **1.3 s** with cache copies on a standby (medians) |
| **Alone, one-pass recovery, BF16** | Changed **47 of 76** answers |
| **Alone, one-by-one replay or restored cache, BF16** | Changed **0 of 114**, with identical logits |
| **Exact cache copy, moved to a different batch, BF16** | Changed **42 of 60** answers |
| **All of the above at FP32** | Changed **0 of 315** |
| **What in the batch matters, BF16** | Padding that is not a multiple of 16, and crossing from 5 to 6 requests |
| **With slots, inside a size group, BF16** | Changed **0 of 160** answers, at no measurable cost in speed |
| **The same in the C++ engine, 6 to 15 rows** | Changed **0 of 240** answers |
| **On an NVIDIA T4 with PyTorch, FP16** | One-pass recovery changed **5 of 20** answers, one-by-one replay into a batch of the same size **0 of 20** |
| **Simulated crashes** | **49,362** answers in 9,000 seeds, **0** wrong. It found 1 real bug, now fixed, and all 6 planted ones ([how](router/README.md#thousands-of-simulated-crashes)) |
| **Tests** | 215, on a tiny random model, no download needed |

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

## Phase 0 results: one request at a time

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

## Phase 0 results: requests sharing a batch

A server decodes many requests together, and after a crash a request joins a
different batch. Here a batch of 4 crashes after 40 tokens. Same model, machine
and versions, 20 prompts, up to 200 tokens.

| How our cache comes back | Batch it joins | BF16 changed | FP32 changed |
|---|---|---|---|
| no crash (control) | the same | 0/20 | 0/20 |
| exact copy (control) | the same 4 requests | 0/20 | 0/20 |
| exact copy | 4, different neighbours | **11/20** | 0/20 |
| exact copy | alone | **16/20** | 0/20 |
| exact copy | 8 | **15/20** | 0/20 |
| replayed by itself | 4, different neighbours | **14/20** | 0/20 |
| replayed in a batch of 4 | 4, different neighbours | **12/20** | 0/20 |
| rebuilt in one pass | 4, different neighbours | **16/20** | 0/20 |

- **An exact copy of the cache is not enough.** It gave the same answer only
  when the request went back to the same batch.
- The ranges are wide with 20 prompts, so the changed rows should not be ranked.
- This is not special to crashes: a batch can also change while a server runs
  normally. That batching affects outputs is already known.

**Where the answers split.** Every one of the 84 changes at BF16 happened at a
word where the top two scores were close:

| Gap between the top two words | Changes caught | Words flagged |
|---|---|---|
| 0 (exact tie) | 36/84 | 1.8% |
| up to 0.125 | 80/84 | 5.8% |
| up to 0.25 | 84/84 | 9.5% |

The gap was measured in the uninterrupted answer. A recovering worker cannot see
that, so whether this works as a warning is still to be tested.

---

## Phase 0 results: what about the batch matters

Our request leaves a batch of 4 with an exact copy of its cache and joins a batch
that differs in one way. BF16, 20 prompts, same model, machine and versions.

| What is different | Answers changed |
|---|---|
| nothing (control) | 0/20 |
| the neighbours' words | 0/20 |
| our position in the batch | 0/20 |
| the lengths of shorter neighbours | 0/20 |
| 2, 3 or 5 requests instead of 4 | 0/20 each |
| 6 requests | **13/20** |
| 8 requests | **13/20** |
| 1 more padding token | **15/20** |
| 2 more | **14/20** |
| 4 more | **17/20** |
| 8 more | **16/20** |
| 16 or 64 more | 0/20 each |

So the other requests' words do not matter. Only the **shape** of the batch does,
and only in two ways. In every row with 0 changes, the first scores after the
move were identical too.

Both numbers fit the MLX 0.33.0 source:

- **5 and 6 requests.** On M3 and later chips, MLX multiplies up to 5 BF16 rows
  in one pass and 6 to 15 rows in several, with the additions grouped
  differently (`gemv_wide_config` in `mlx/backend/metal/matmul.cpp`).
- **16 padding tokens.** Attention deals tokens out to 32 lanes and adds the lanes
  up at the end (`kernels/sdpa_vector.h`). Padding moves every token to another
  lane. A shift of 16 swaps the two halves, which would leave a pairwise sum
  unchanged. How the hardware adds the lanes is not documented, so this part is
  an explanation that fits, not a proof.

These numbers belong to this MLX version and chip. Other hardware will differ.

---

## Phase 0 results: keeping the answer the same

The experiment above suggests two rules:

1. **Slots.** Every request starts at position 0 of its own row, and unused space
   goes at the end, masked. Nothing can shift it.
2. **Size groups.** A batch stays in the group it started in: 2 to 5 requests, or
   6 to 15. A request that would be alone gets a spare row.

The expected column was written into the script before it was first run. BF16,
20 prompts, crash after 40 tokens.

| First batch | After the crash | Expected | Changed |
|---|---|---|---|
| 4 | the same batch (control) | same | 0/20 |
| 4 | exact copy, 4 different neighbours | same | 0/20 |
| 4 | exact copy, 5 requests | same | 0/20 |
| 4 | exact copy, alone with a spare row | same | 0/20 |
| 4 | replayed one by one, 4 different neighbours | same | 0/20 |
| 4 | no crash, different neighbours from the start | same | 0/20 |
| 4 | exact copy, alone | changes | **19/20** |
| 4 | exact copy, 8 requests | changes | **17/20** |
| 4 | rebuilt in one pass, 4 different neighbours | changes | **16/20** |
| 8 | the same batch (control) | same | 0/20 |
| 8 | exact copy, 8 different neighbours | same | 0/20 |
| 8 | exact copy, 6 requests | same | 0/20 |
| 8 | exact copy, 12 requests | same | 0/20 |
| 8 | exact copy, 4 requests | changes | **15/20** |

In every row expected to stay the same, the scores after the move were identical
too. In every row expected to change, they moved for all 20 prompts.

**Speed:** 38.5 ms per step with slots and 38.5 ms with ordinary left padding, for
a batch of 4.

Fixing the shape of a batch to get repeatable answers is not a new idea: see
CoRun and BlockLock in [related work](docs/RELATED_WORK.md). Applying it to crash
recovery is what this project is about.

**Limits**

- One model, one machine, greedy decoding, answers of up to 200 tokens.
- The crash is simulated inside one process.
- Longer inputs may take other code paths. MLX switches attention kernels at
  4096 cached tokens for this kind of model.
- Keeping to a size group costs something when traffic crosses it. The engine
  avoids that by always using 6 to 15 rows ([why](docs/DESIGN.md)).

---

## The same on an NVIDIA GPU

Everything above ran on an Apple M4 with MLX. This asks the same on a Tesla T4 with PyTorch
2.14 at FP16, which that card has instead of BF16. Same model, 10 prompts, each answer lost
at 2 places and moved into a batch with other requests:

| Cache rebuilt by | Into a batch of | Answers changed |
|---|---|---|
| nothing lost, only other neighbours | 8 rows | **0 of 10** |
| one pass over everything | 8 rows | 5 of 20 |
| one token at a time | 8 rows | **0 of 20** |
| an exact copy | 8 rows | **0 of 20** |
| one token at a time | 3 rows | 3 of 20 |
| one token at a time | 1 row | 5 of 20 |

**The idea carries over, the size groups do not.** On the M4, any batch of 6 to 15 rows gives
the same bits. On the T4, of the 14 other sizes tried, only 9 rows gave the same scores as 8.
So an engine there should always run **one fixed number of rows**. Which row a request is in,
who its neighbours are and how long they are made no difference.

- 0 of 20 still allows a true rate of up to 17% (95% range). The stronger sign is that the
  scores were equal bit for bit in all 5 requests compared, over 24 steps.
- This was a small PyTorch program with the engine's layout, not the C++ engine, and one
  GPU model. The output is in [`results/nvidia_t4_float16.txt`](results/nvidia_t4_float16.txt).

---

## The C++ engine: exact at every batch size

The [engine](engine/) saves a request after 40 tokens, and a second engine continues
it next to other requests. BF16, 20 prompts, up to 200 tokens, same model and machine.

| In the second engine | Expected | Changed | Scores moved |
|---|---|---|---|
| exact copy, 6 to 15 rows, all busy (10 sizes) | same | 0/200 | 0/200 |
| exact copy, 6 rows, 5 of them spare | same | 0/20 | 0/20 |
| no copy, delivered tokens replayed, 8 rows | same | 0/20 | 0/20 |
| exact copy, 4 rows, the wrong size group | changes | **15/20** | 20/20 |

Both engines run in one process, so this is still a simulated crash.

**Speed next to mlx-lm's own server,** with the same questions over HTTP. Time per token
compared with mlx-lm in the run next to it, 4 pairs per session on the M4:

| Users at once | First session, median (range) | Second session, on a hotter laptop |
|---|---|---|
| 1 | +2% (+1% to +4%) | +21% (+1% to +27%) |
| 3 | −2% (−3% to +9%) | +13% (−2% to +29%) |
| 6 | +2% (−6% to +5%) | +13% (−12% to +19%) |
| 15 | −3% (−10% to +2%) | −2% (−25% to +7%) |

- **The same question, a different answer.** 15 questions, each asked alone first, up to 200
  tokens, temperature 0:

  | Answers that changed | mlx-lm | Revenant |
  |---|---|---|
  | next to 14 other users | **12 of 15** | **0 of 15** |
  | alone, but after earlier chats | **13 of 15** | **0 of 15** |

  In the second row mlx-lm reuses the start of earlier prompts, which saves time. Neither is
  a bug: it is the rounding described above, and mlx-lm does not promise otherwise. Revenant
  does not reuse prompts, so there it pays with time for the same answer.
- The first session was close to equal. In the second, this engine was slower with up to 6
  users. A third one with the same code, one user, a cool laptop and a rest between runs
  gave +3% (−20% to +13%, 6 pairs). So the code was not the reason, and heat probably was.
- With 15 users arriving at once, the first token takes 0.81 s, against 0.35. Prompts are
  read alone here, and up to 8 together there. For one user it is 0.08 s against 0.11.
- Only mlx-lm was compared. How the comparison is kept fair is in
  [`engine/speed_test.py`](engine/speed_test.py), and all outputs are in
  [`results/`](results). The line "13 of 15 different next to
  other users" in `speed_bfloat16.txt` came from an older check that mixed up both causes.

**When memory is short,** a long chat waits first in line until everyone's full answer
fits. With a limit of 1.2 GB, a chat of 2,056 tokens waited 10 seconds behind 14 short
ones, 1.08 GB were really used, and 0 of 20 answers changed. How it works is in the
[engine's README](engine/README.md#when-memory-is-short).

---

## The cluster: `kill -9` with real processes

Two workers and a [router](router/), each its own process. Six users ask at once, one
worker is lost in the middle, and every answer is compared with the one from a run
without a crash. BF16, up to 120 tokens, 10 rounds of each kind, same model and machine.

| Worker lost by | Answers | Lost their worker | Changed | Failed |
|---|---|---|---|---|
| `kill -9` | 60 | 30 | **0** | 0 |
| freezing for 7 seconds, then waking up | 60 | 30 | **0** | 0 |

**The cost is a pause.** In this test every delivered token was replayed, so the pause grew
with the answer. A killed worker is noticed at once, but a frozen one only after 5 seconds
without progress.

**Copies shorten it.** Every 32 tokens, a worker now sends the new part of its cache to a
standby, which then replays only the last few tokens. Answers of up to 400 tokens, 3
rounds of each kind:

| | Lost their worker | Changed | New tokens after (median) | Longest pause after `kill -9` |
|---|---|---|---|---|
| Replay everything | 16 | **0** | 7.7 s | 11.4 s |
| Copies every 32 tokens | 15 | **0** | **1.3 s** | **1.4 s** |

**What copies cost:** normal answers were about 2% slower (median of 6 pairs, from 2%
faster to 15% slower). The spread is mostly heat. This Mac has no fan, and runs without
copies went from 65 to 90 ms per token as it warmed up, so the test alternates.

![The router is killed after 100 tokens, a new one goes on 1.9 seconds later, and all 250 tokens match an answer without a crash](docs/demo_router.gif)

*The router dies in the middle of the answer. A new one, started after 1 second, goes on
without knowing anything about the old one: `python router/demo.py --crash router`.*

**The router can die too.** It keeps nothing that has to survive: the client
[asks again](router/client.py) with the tokens it has. Answers of up to 200 tokens, 5
rounds of each kind, with copies. The router was started again after 1 second:

| Lost | Answers | Cut off | Changed | Longest pause, median | Worst |
|---|---|---|---|---|---|
| A worker, by `kill -9` | 30 | 15 | **0** | 0.4 s | 1.6 s |
| A worker, frozen | 30 | 15 | **0** | 2.9 s | 6.6 s |
| The router | 30 | 29 | **0** | 2.4 s | 4.0 s |
| The router and a worker together | 30 | 30 | **0** | 2.6 s | 5.4 s |

**Limits**

- Both workers share one Mac and one GPU. No network between machines was tested.
- With 0 of 180, the true rate could still be up to about 2% (95% range), and the 180
  come from only 20 different prompts.
- A client that does not ask again, such as `curl`, loses the rest of its answer when the
  router dies. Going on at a different router is tested only on the tiny model.

---

## Quick start

Needs an Apple Silicon Mac with 16 GB, Python 3.10+, [Go](https://go.dev/dl/) 1.25+ and a
C++20 compiler (`xcode-select --install`). CMake is installed by the commands below. The
first run downloads the model (about 3 GB).

**Build the engine and the router:**

```bash
git clone https://github.com/sameer-sde/revenant && cd revenant
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt cmake

cmake -S engine -B engine/build && cmake --build engine/build -j
(cd router && go build -o router .)
```

**See an answer survive a crash:**

```bash
python router/demo.py                  # kills the worker that is answering
python router/demo.py --crash router   # kills the router instead
```

**Run the experiments.** These need only Python, not the build:

```bash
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
| 0. Does recovery change answers? | ✅ Done |
| 1. Engine in C++: slots, batching, pausing, HTTP server | ✅ First version, not compared with the Python batch experiments |
| 2. Cluster: a router and several workers | ✅ On one machine, without separate prefill and decode workers |
| 3. Recovery: survive `kill -9` | ✅ Workers and the router |
| 4. Proof: simulated crashes, after [Phantom](https://github.com/sameer-sde/phantom-kv) | ✅ 9,000 seeds, 6 of 6 planted bugs caught |
| 5. Study and paper | 🔨 NVIDIA test done, paper drafted |

Details in [docs/ROADMAP.md](docs/ROADMAP.md).

## Project structure

```
engine/                              the serving engine in C++, with an HTTP server
router/                              the router in Go, and the kill -9 test
experiments/recovery_experiment.py   one request at a time
experiments/batch_experiment.py      recovery into a batch with other requests
experiments/cause_experiment.py      what about the batch changes the answer
experiments/fix_experiment.py        a layout meant to keep answers the same in any batch
experiments/nvidia_experiment.py     the same questions on an NVIDIA GPU, with PyTorch
experiments/group_speed.py           what keeping to small groups costs in speed
results/                             raw phase 0 data and printed tables
tests/                               tests on a tiny random model
docs/DESIGN.md                       the question, the methods, the planned system
docs/paper/                          the paper, as LaTeX and PDF
docs/RELATED_WORK.md                 what already exists
docs/ROADMAP.md                      phases and when each is done
docs/DEVLOG.md                       day-by-day progress
CHANGELOG.md                         what each release contains
```

## Author

**Sameer Ahmed** · [GitHub](https://github.com/sameer-sde) · [Phantom](https://github.com/sameer-sde/phantom-kv)

MIT licensed.
