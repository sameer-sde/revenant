# Devlog

One entry per working day: what changed, what was learned, what's next.

## Day 1 — 2026-12-23

**Decided**
- Started from "what is the cheapest way to recover a request?" A first search
  showed that is well covered (DéjàVu, GhostServe, LUMEN).
- New question: does the recovered answer stay the same, and what does it cost
  to guarantee that? See [RELATED_WORK.md](RELATED_WORK.md).

**Built**
- `experiments/recovery_experiment.py`: one uninterrupted answer as the
  reference, five recovery methods, and a no-crash control.
- 14 tests on a tiny random model, including a deliberately corrupted cache.

**Debugged**
- `TypeError: contiguous(): incompatible function arguments`. In mlx-lm 0.32,
  `KVCache.state` holds keys, values *and* an integer offset, and the arrays
  include unused padding. Snapshots now copy only the filled part of the keys
  and values, which also gives an honest cache size.

**Results**
- Control: 0 of 20 changed at both precisions, so the setup is repeatable.
- BF16: one-pass recovery changed 47 of 76 answers. One-by-one replay and
  restored caches changed 0 of 114, with identical logits.
- FP32: 0 of 195 changed. The logit shift fell from up to 0.5 to under 0.0001.
- `ckpt+replay` was exact and 5 to 7 times faster than a full `replay`, but
  about twice as slow as `rebuild`.

**Odd**
- FP32 `ckpt+rebuild` took 227 ms after 40 tokens and only 99 ms after 150. More
  work should not be faster. Not explained yet, so FP32 timings are not in the README.

**Then: requests sharing a batch**
- Built `experiments/batch_experiment.py`, with a restored copy of the whole
  batch as a second control. Both controls changed 0 of 20.
- BF16: an exact copy of the cache changed 42 of 60 answers after moving to a
  different batch. So saving the cache is not enough by itself.
- FP32: 0 of 120 changed in the same tests.
- All 84 changes happened where the top two words were within 0.25 of each other.
- The guess beforehand was that batch size would matter. A batch of the same
  size with different neighbours changed answers too, so size is not the whole story.

**Then: what about the batch matters**
- Built `experiments/cause_experiment.py`, which changes one thing at a time.
- Neighbours' words, position, shorter neighbours' lengths, and 2, 3 or 5
  requests: 0 of 20 changed each, with identical scores.
- 6 or 8 requests: 13 of 20 each. Padding of 1, 2, 4 or 8: 14 to 17 of 20.
  Padding of 16 or 64: 0 of 20.
- The first quick run had only +1, +16 and +64. The +16 result was a surprise and
  led to the +2, +4 and +8 rows.
- Read the MLX source: up to 5 BF16 rows are multiplied in one pass, and
  attention uses 32 lanes. Both fit the measurements.

**Then: keeping the answer the same**
- Built `experiments/fix_experiment.py`: slots (no padding in front of a request)
  and size groups. The expected result of every row was written down first.
- All 14 predictions held. 0 of 200 changed where no change was expected, controls
  included, and the scores moved in 80 of 80 cases where a change was expected.
- 38.5 ms per step with slots and with ordinary padding.

**Read**
- CoRun and BlockLock already use fixed shapes to get repeatable answers on NVIDIA
  GPUs. Neither covers crashes. Vosti covers recomputing an evicted cache, on one GPU.
- Dynamo's open PR #19831 gets exact continuation after migration, but only in the
  engines' slower batch-invariant modes.
- So fixed shapes are not a new idea. Using them for crash recovery is the part
  not found.

**Then: which size group**
- Expected groups of 2 to 5 taking turns to cost about the same as one large batch.
  Wrong: 1.88 times as long at 10 users, and no faster with one user.
- Decision: batches always hold 6 to 15 rows, filled up with spare rows.

**Then: the engine starts**
- `engine/`: Qwen2 in C++ on MLX, one request at a time. On a tiny random model on
  a Linux CPU, tokens and scores are bit for bit the same as mlx-lm.

- On the M4 with Qwen2.5-1.5B at BF16: same tokens and identical scores on 3 of 3
  prompts, about 34 ms per token.
- Slot KV cache in C++, then batches of 6 to 15 rows with a waiting line, and
  saving and resuming a request.
- Scheduling rules: read a prompt alone in one pass, keep finished rows as spare
  rows, clear spare rows after every step, and wait when all 15 rows are taken.
- A failing recovery test turned out to be a bug in the test, which used a
  temporary after it was destroyed. The trace showed that the tiny model repeated
  one word, so a lost token could have gone unnoticed. Switched to one with varied answers.

- C++ crash test on the M4: 0 of 240 changed and no score moved, at every size from
  6 to 15 rows, with spare rows, and with replay. The wrong size group changed 15 of 20.

- Pausing: when someone has waited 200 steps, the newest request gives up its row and
  gets the next free one. Nobody is paused twice, and never the oldest.
- The first plan had a memory limit for paused caches and a rule for dropping some.
  Allowing only one paused request at a time made both unnecessary.
- Found while checking the plan: a request that waited 10 seconds to get in would have
  been the newest, and so the first to be paused. It now keeps its row.

- Pausing on the M4: a request that was restored, then paused and brought back, gave
  the same answer in 40 of 40 runs.
- HTTP server: one thread owns the engine, connections pass it messages, and leaving
  cancels a request. MLX streams belong to a thread, so the model is loaded there too.
- Considered pausing a user whose buffer is full. Not needed: the tokens of a whole
  answer are a few KB, while a paused request holds megabytes of cache.
- Bug found by hand: two servers could start on the same port, because the HTTP
  library allows it by default. The second one now refuses to start.

- Router in Go: least busy worker, one connection per attempt, and moving an answer when
  a worker dies or shows no progress for 5 seconds.
- Crash test with real processes on the tiny model: 72 answers, 36 of them lost their
  worker to `kill -9` or a freeze, 0 changed.
- Found by that test: `"delivered": null` crashed the server. An exception inside a nested
  initializer made GCC free the same memory twice. The address sanitizer pointed to
  the line. Any user could have done this with one request.
- Also found: a limit of 0.5 seconds without progress declared healthy workers dead,
  and moving their work caused more false alarms until requests failed. The router now
  refuses less than 2 seconds.

- First run with Qwen2.5-1.5B on the M4: 24 answers, 12 of them lost their worker to
  `kill -9` or a freeze, 0 changed. The pause grows with the answer, because the new
  worker replays it: 3.6 seconds after 100 tokens in the demo.

- The full test on the M4: 120 answers, 60 of them lost their worker, 0 changed.
  New tokens came 2.3 seconds after the loss was noticed (median).
- Release v0.2.0.

- Copies of the cache on a standby worker, every 32 tokens, new entries only. Pause after
  a loss was noticed on the tiny model: 1060 ms without copies, 54 ms with them (median).
- Found while building it: a copy can be ahead of the user, because the worker died with
  tokens still on their way. The cache has to be cut back to what was delivered.
- The plan had attempt numbers on copies. Checking the tokens is enough: recovery is
  exact, so equal tokens mean equal cache bits.
- Bug found by the tests: clients sent JSON with a form content type, which the HTTP
  library limits to 8 KB. A long chat would have been refused.

- On the M4, answers of up to 400 tokens: the median pause after a loss was noticed fell
  from 7.7 to 1.3 seconds. 31 answers lost their worker, 0 changed.
- Normal answers looked 26% slower with copies. That run had come second, on a hot
  laptop. Alternating off, on, on, off gave about 2%, and runs without copies alone went
  from 65 to 90 ms per token. Same mistake as the first timing test: a fixed order.

## Day 2 — 2026-12-24

**Built**
- Surviving a crash of the router. The plan was a record on disk and workers that wait 15
  seconds. While planning the code it turned out that neither is needed: the client has
  the prompt and the tokens, and recovery is exact, so it can simply ask again. See
  [DESIGN.md](DESIGN.md).
- `router/client.py`, which does that, and is now used by the chat, the demo and the tests.
- The crash test can also kill the router, or the router and a worker at the same moment.
  On the tiny model: 96 answers, 72 of them cut off, 0 changed.

**Measured** on the M4 with Qwen2.5-1.5B at BF16
- 120 answers, 89 of them cut off, 0 changed. 59 of the 89 lost their router.
- Longest pause for a lost router: 2.4 s (median), of which 1 s is the router being down.
- With a memory limit of 1.2 GB, 1.08 were used. A chat of 2,056 tokens waited 10 seconds
  behind 14 others, and 0 of 20 answers changed.
- Computing only the last scores of a prompt: identical bits for 8 of 8 prompts, up to
  2,927 tokens.

- A memory limit in the engine. A chat that does not fit yet waits first in line, and
  nobody overtakes it. See [DESIGN.md](DESIGN.md).

- Speed next to mlx-lm's own server, 1 to 15 users. The first 40 runs were the same within
  the noise. In the next 40, on a hotter machine, this engine was 13 to 21% slower with 1
  to 6 users, and equal with 15. A third session with the same code on a cool machine gave
  3% for one user, so it was probably heat.
- The first token was slower: 0.98 s against 0.38 with 15 users arriving at once. Part of
  it was a step for everyone after each prompt. The engine now reads up to 4 in a row: 0.81 s.

- A simulation in the style of Phantom: the real router on a fake clock and network, workers
  whose cache holds tags, and crashes from a seed. 9,000 seeds, 49,362 answers, 0 wrong.
  All six bugs planted on purpose are noticed.
- The same questions on an NVIDIA T4 with PyTorch at FP16: one-pass recovery changed 5 of 20
  answers, one-by-one replay and exact copies 0 of 20 in a batch of the same size.

**Found**
- On the T4, 8 rows match only 9, not 6 to 15 as on the M4. The length of the neighbours,
  which mattered on an ordinary CPU, made no difference there.
- The simulation found a real bug, in 1 of its first 3,000 seeds: cache copies were matched
  by key and answer, but not by question. A test showed the same in the C++ engine.
- At first the simulation missed two of the six planted bugs: a machine without power still
  closed its connections, and two users rarely had the same key.
- A check of mine was wrong. It said 13 of 15 of mlx-lm's answers were different next to
  other users, but the two sides also differed in whether mlx-lm could reuse the start of
  earlier prompts. A run with a single user gave it away. The check now separates the two.
- The router chose a worker and counted the request in two steps, so requests that arrived
  together could all go to the same worker. The tests on GitHub caught it.
- Reading a prompt of 4,000 tokens took more memory than its cache, mostly for scores that
  nobody used. They are no longer computed.
- The first memory limit was wrong: 1.39 GB used with a limit of 1.2. Only measuring the
  real peak showed it. Growing the batch needed the old and the new cache at once.

**Next**
- The paper, a new demo recording, and release v0.3.0.
- Later: the near-tie warning, which matters less now that changes can be prevented.
