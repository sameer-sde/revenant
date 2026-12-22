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
- None yet. Only the tiny random model has been run, on a Linux CPU.

**Next**
- Run on the M4 at BF16, then FP32, and commit the raw CSV files.
- Read Dynamo issue #19213 and PR #19831 in full.
