# Roadmap

| Phase | Deliverable | Done when |
|---|---|---|
| 0. Does it happen? | Single-request recovery experiment | 🔨 Results on Apple Silicon at BF16 and FP32, with the control unchanged |
| 1. Engine | Continuous batching, paged KV, prefix cache, preemption | Tokens match a reference implementation |
| 2. Cluster | Router, prefill and decode workers in separate processes | KV transferred and verified |
| 3. Recovery | Failure detection, epochs, all recovery methods | `kill -9` on any worker loses no request |
| 4. Proof | Simulated cluster under Phantom, replicated router | Seeded crash campaigns pass; planted bugs are caught |
| 5. Study | Divergence against cost, with batching and load | Paper, raw data and demo |

**Decision after phase 0:** if recovery almost never changes an answer, test
batched requests next, and rethink the question if that shows nothing either.
