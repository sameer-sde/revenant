# Related work

Two passes on 2026-12-23. Not a full review. CoRun, BlockLock, Vosti and the
Dynamo pull request were read through summaries, not line by line.

| Work | What it covers |
|---|---|
| [DéjàVu](https://arxiv.org/abs/2403.01876) | Replicates the KV cache so requests survive a worker failure |
| [SpotServe](https://arxiv.org/abs/2311.15566) | Serving on preemptible machines, with progress saved per token |
| [GhostServe](https://arxiv.org/abs/2605.00831) | Erasure-coded KV checkpoints, combined with recomputation |
| [LUMEN](https://arxiv.org/abs/2606.17787) | Load-aware checkpoint placement and recovery scheduling |
| [Dynamo request migration](https://docs.nvidia.com/dynamo/latest/kubernetes/fault-tolerance/request-migration) | Continues a request on another worker by replaying its tokens |
| [Stage-Replay Divergence](https://arxiv.org/abs/2607.28495) | Rebuilding a cache in one pass changes later tokens at BF16 (not about crashes) |

Fast recovery is well studied, and this project does not claim it as new.

## Repeatable answers

| Work | What it covers | Crash recovery |
|---|---|---|
| [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | Why batch size changes answers, and kernels that avoid it | No |
| [CoRun](https://arxiv.org/abs/2608.14376) | Ordinary kernels with decode always padded to a fixed number of rows | No |
| [BlockLock](https://arxiv.org/abs/2611.06977) | Ordinary kernels with a fixed batch size and padded width | No |
| [Same Request, Different Answer](https://arxiv.org/abs/2609.04748) | Reusing the cache of a shared prompt changes answers, more so when quantized | No |
| [Vosti](https://arxiv.org/abs/2609.38981) | Verified kernels where prefill and decode agree exactly. One GPU | No |
| [Dynamo PR #19831](https://github.com/ai-dynamo/dynamo/pull/19831) (open) | Tests exact continuation after migration, using the engines' batch-invariant modes | Yes, at 1.5 to 2.1 times the latency of a single request |

The slot layout here follows the same principle as CoRun and BlockLock: keep the
shape fixed and ordinary kernels become repeatable. It was reached from the
measurements in this repository, but those papers came first.

**The part not found so far:** exact recovery on another worker, with ordinary
kernels and close to normal speed.

## To read in full

- Dynamo [issue #19213](https://github.com/ai-dynamo/dynamo/issues/19213) and PR #19831.
- CoRun, BlockLock and Vosti.
- FailSafe (arXiv 2511.14116).
