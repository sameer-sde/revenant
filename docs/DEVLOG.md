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

**Next**
- Batch other requests alongside the recovered one, as a real server does.
- Read Dynamo issue #19213 and PR #19831 in full.
