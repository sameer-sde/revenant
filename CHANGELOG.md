# Changelog

Each release marks a finished phase of the [roadmap](docs/ROADMAP.md). Day-by-day
details are in the [devlog](docs/DEVLOG.md).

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
