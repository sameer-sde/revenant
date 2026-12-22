# Related work

First pass, 2026-12-23: a few searches, not a full review.

| Work | What it covers |
|---|---|
| [DéjàVu](https://arxiv.org/abs/2403.01876) | Replicates the KV cache so requests survive a worker failure |
| [SpotServe](https://arxiv.org/abs/2311.15566) | Serving on preemptible machines, with progress saved per token |
| [GhostServe](https://arxiv.org/abs/2605.00831) | Erasure-coded KV checkpoints, combined with recomputation |
| [LUMEN](https://arxiv.org/abs/2606.17787) | Load-aware checkpoint placement and recovery scheduling |
| [Dynamo request migration](https://docs.nvidia.com/dynamo/latest/kubernetes/fault-tolerance/request-migration) | Continues a request on another worker by replaying its tokens |
| [Stage-Replay Divergence](https://arxiv.org/abs/2607.28495) | Rebuilding a cache in one pass changes later tokens at BF16 (not about crashes) |

Fast recovery is well studied, and this project does not claim it as new. The
comparison of recovery methods by whether the answer stays the same is the part
not found so far.

## To read in full

- Dynamo [issue #19213](https://github.com/ai-dynamo/dynamo/issues/19213) and
  [PR #19831](https://github.com/ai-dynamo/dynamo/pull/19831): exact continuation
  after migration. The closest work found, and it may already answer part of the question.
- FailSafe (arXiv 2511.14116) and batch-invariant kernels.
