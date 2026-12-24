# Changelog

Each release marks a finished phase of the [roadmap](docs/ROADMAP.md). Day-by-day
details are in the [devlog](docs/DEVLOG.md).

## Unreleased

- The main experiment on an NVIDIA T4: the idea carries over, the size groups do not.
- Fixed: cache copies of another question could be used if two requests had the same key and
  their answers began with the same words. The simulation below found it.
- Thousands of simulated crashes with a model without weights, and planted bugs.
- `engine/speed_test.py` compares the engine with mlx-lm's own server.
- First tokens come sooner when many users arrive together.
- The engine has a memory limit (`--memory-gb`, 2 by default). A long request waits, first
  in line, until it fits. One that can never fit is refused at once. On an M4, 1.08 GB were
  used with a limit of 1.2, and 0 of 20 answers changed.
- Reading a long prompt takes much less memory: up to 1.2 GB of unused scores are gone.
- Answers that a crash cut off no longer wait behind requests that have not started.
- A crash of the router no longer loses answers: the client asks again with the tokens it
  has, and any router continues. On an M4, 59 answers lost their router and 0 changed.
- Cache copies on a standby worker, every 32 tokens, new entries only. For answers of up
  to 400 tokens, the median pause fell from 7.7 to 1.3 seconds, with 0 answers changed.
  Normal answers were about 2% slower.
- Clients can send prompts longer than 8 KB.
- Fixed: requests that arrived at the same moment could all be sent to the same worker.

## v0.2.0 (An answer survives `kill -9`)

- **Engine** in C++ on MLX: Qwen2 with a slot KV cache, batches of 6 to 15 rows, a
  waiting line, pausing, cancelling, and an HTTP server that streams tokens. For one
  request, tokens and scores are bit for bit the same as mlx-lm.
- **Exact in any batch:** a request saved in one engine and continued in another gave
  the same answer in 240 of 240 runs, at every size from 6 to 15 rows.
- **Router** in Go: when a worker is killed or frozen, another one continues the answer
  after the last token the user got. A worker that wakes up late cannot reach the user.
- **Crash test** with real processes on an M4: 60 answers lost their worker, 0 changed.
  New tokens came after 2.3 seconds (median) once the loss was noticed.
- **Demo:** `python router/demo.py` shows a crash and a recovery in one window.

Not done yet: a crash of the router, a memory limit in the engine, and shorter pauses.

## v0.1.0 (Phase 0: does an answer survive a crash?)

Four experiments on Qwen2.5-1.5B-Instruct, on a MacBook Air M4. The crash is
simulated inside one process.

- **Alone:** rebuilding the KV cache in one pass changed 47 of 76 answers at BF16.
  Replaying one token at a time, or restoring a copy, changed 0 of 114.
- **In a batch:** an exact copy of the cache still changed 42 of 60 answers when
  the request moved to a different batch.
- **Cause:** the shape of the batch, not the other requests' words.
- **Prevention:** with every request starting at position 0 and the batch kept in
  its size group, 0 of 160 answers changed, at no measurable cost in speed.
- **FP32:** 0 of 315 answers changed in the first two experiments.
- 118 tests, raw data for every run, and a list of related work.
