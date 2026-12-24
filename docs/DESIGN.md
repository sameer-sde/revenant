# Design

This is the plan. Each part is marked built or not built, and that changes only
when the code and its tests are in this repository.

## The question

An LLM server keeps a request's state in its KV cache. If the worker holding it
crashes mid-answer, another worker must rebuild that state to continue.

> How often does each recovery method change the rest of the answer, and what is
> the cheapest way to guarantee that it does not?

## Why recovery can change an answer

The original worker built its KV cache in two ways: the prompt in one pass
(prefill), then one token at a time (decode). A recovering worker often builds
all of it in one pass. The mathematics is the same, but floating-point addition
is not associative, so a different batch shape can round differently. If two
candidate tokens are nearly tied, that can pick the other one, and everything
after it follows a different path.

## Recovery methods compared

| Method | What it does | Expected cost |
|---|---|---|
| `rebuild` | Re-read prompt + delivered tokens in one pass | Compute, grows with length |
| `replay` | Re-read the prompt, then feed delivered tokens one by one | Slowest |
| `restore` | Load a full copy of the KV cache | Memory and network all the time |
| `ckpt+replay` | Load the last periodic copy, replay the missing tokens one by one | In between |
| `ckpt+rebuild` | Load the last periodic copy, process the missing tokens in one pass | In between |

## Where the crash falls

After `k` tokens have been delivered, the KV cache holds the prompt and the
first `k - 1` of them. Token `k` was sent to the user but not yet fed back into
the model. Every method must end in exactly that state plus token `k`. An
off-by-one here would lose or repeat a token.

## Rules for an exact answer (tested in phase 0)

At BF16 an exact copy of the KV cache is not enough. The request must also be
computed in the same shape as before:

1. **Slots:** every request starts at position 0 of its own row. No padding in front.
2. **Size groups:** a batch never leaves the group it started in. A spare row is
   added when needed.
3. **No one-pass rebuild:** lost tokens are replayed one at a time, or restored
   from a copy. The prompt itself is always prefilled alone, in one pass.

## Which size group: always 6 to 15

A request can only recover into the size group it left, so the whole cluster
should use one group. Two rules were timed (`experiments/group_speed.py`, BF16,
milliseconds for every user to get one token, M4):

| Users | Groups of 2 to 5, taking turns | One batch of 6 to 15 |
|---|---|---|
| 1 | 36.6 | 36.5 |
| 5 | 38.1 | 36.8 |
| 6 | 73.5 | 37.5 |
| 10 | 75.5 | 40.2 |
| 15 | 113.1 | 50.9 |

The rule was fixed before the run: above 1.5 times the time at 10 users, small
groups lose. They took 1.88 times as long, so **batches always hold 6 to 15 rows,
and empty places get spare rows.** Spare rows cost almost no time, even with one user.

A likely reason: each step has to read all 3 GB of weights from memory, and that
takes about as long for 6 rows as for 1. Two groups read them twice.

- More than 15 users: a second batch of at least 6, and a queue when memory is full.
- Every size from 6 to 15 gave exact answers in the C++ engine (0 of 200 changed).

## When memory is short

**The problem:** all rows are as long as the longest request. With 14 short chats running,
one chat of 4,000 tokens takes the cache from about 0.1 to 1.8 GB.

**Decided:** the long chat waits, in a strict first come, first served line. Refusing it
could go on forever, and pausing others would freeze answers that users are reading.

- **It cannot wait forever.** Nobody new gets in while it is first in line, so the running
  chats only finish. It waits at most as long as they need to reach their `max_tokens`.
- **It does not need all of them to finish**, only enough for everyone's full answer to
  fit. Counting the final size means an answer never runs out of memory halfway.
- **A chat that would not fit alone is refused at once.** It would block the line forever.
- **The cost:** short chats behind it wait too, while some memory is unused.
- **Answers that a crash cut off go to the front.** Their users watch an answer that
  stopped. The long chat still gets in: one crash cuts off at most the answers of one
  worker. Only workers that keep crashing could hold it back.

**Found while building it:**

- Alone still means 6 rows, because of the size group rule. The smallest batch for a
  chat of 4,096 tokens is 0.7 GB, not 0.12.
- Reading a prompt computed scores for the whole vocabulary at every position, 1.2 GB for
  4,000 tokens, and used only the last. Computing one row alone would use another kernel
  and round differently. MLX works in blocks of 64 rows here, so the engine now computes
  the last 65 to 128 positions, starting at a block. `compare.py` checks that every bit
  is the same as when everything is computed.
- The first runs on the M4 used 1.39 and 1.35 GB with a limit of 1.2. The rule had left out
  the room the model needs to work while it reads. And when the batch grew, all layers
  were copied at once, so the old and the new cache existed together. A small test showed
  111% extra. The engine now copies one layer at a time.
- Finished chats gave nothing back while others were running. The batch is now rebuilt
  without them when that is needed. Changing rows is safe, because every request starts
  at position 0 of its own row.

## If the router itself crashes

The router keeps nothing that has to survive. The client has the prompt and every token
it received, so it asks again, at the same router once it is back or at another one, and
the answer goes on from there.

**What was planned first:** a record on disk with each request's attempt number and
worker, and workers that keep going for 15 seconds without a router. The attempt number
had to survive, or a new router could trust an old worker.

**Why it is not needed:**

- Recovery is exact, so it does not matter which worker continues, or whether an old one
  is still running. The tokens would be the same.
- The last token the user got is known only to the user anyway. A router's record could
  never be right about it, because tokens can be lost on the way.
- An old worker or a frozen router cannot reach the user: the client listens only to its
  newest connection. The fence moved to the client.

**What it costs:** the client has to ask again. `router/client.py` does. A client that
does not, such as plain `curl`, loses the rest of its answer.

## Planned system (partly built)

```mermaid
flowchart LR
    U([Users]) --> R["Router<br/>placement · failure detection<br/>delivered-token log"]
    R --> P["Prefill worker"]
    P -->|KV cache| D1["Decode worker 1"]
    R -.->|recover| D2["Decode worker 2"]
    D1 -->|tokens| R
    D2 -->|tokens| R
    R --> U
```

- **Engine:** continuous batching, paged KV cache, prefix sharing, preemption.
- **Zombies:** a worker that looked dead can come back. Each request carries an
  epoch, raised at every recovery; tokens and KV writes from an older epoch are
  rejected.
- **Router:** its request log is replicated, so it is not a single point of failure.
- **Testing:** the cluster runs in one process on a fake clock and network, and
  each cache entry is a tag, as in [Phantom](https://github.com/sameer-sde/phantom-kv), so every read is checked.

## Known limits

- The size groups (1, 2 to 5, 6 to 15) come from MLX 0.33.0 on M3 and later chips.
  Another version or chip needs its own measurement. On an NVIDIA T4 with PyTorch the groups
  were much smaller: 8 rows matched only 9. A fixed number of rows is the safe rule there.
- Workers sharing one Mac share one GPU, so cluster throughput measured there
  will not represent separate machines.
