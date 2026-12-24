# Roadmap

| Phase | Deliverable | Done when |
|---|---|---|
| 0. Does it happen? | Recovery experiments, alone and in a batch | ✅ Done: it happens at BF16, and slots with size groups prevent it |
| 1. Engine | C++ on MLX: slot KV cache, continuous batching inside size groups, preemption | Tokens match the Python experiments, in any batch of the same size group. ✅ First version: alone, tokens and scores equal mlx-lm's for 8 of 8 prompts, and 240 of 240 answers stayed the same in batches of 6 to 15. Its batches were not compared with the Python batch experiments |
| 2. Cluster | Router, prefill and decode workers in separate processes | KV transferred and verified. ✅ Done on one machine: KV copies go to another worker process and are checked before use. Separate prefill and decode workers were not built |
| 3. Recovery | Failure detection, epochs, all recovery methods | ✅ Done: `kill -9` on a worker or the router loses no request, and answers are identical |
| 4. Proof | Simulated cluster under Phantom, replicated router | ✅ Done for the router: 9,000 seeds pass, and all six planted bugs are caught |
| 5. Study | Exactness against cost under load, and one NVIDIA GPU | Paper, raw data and demo. 🔨 Raw data, demo and the NVIDIA test are done, the paper is a draft |

**Decision after phase 0:** go on. Recovery changes answers at BF16, the cause is
the shape of the computation, and keeping the shape fixed prevents it.
