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

## Planned system (not built)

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
  [Phantom](https://github.com/sameer-sde/phantom-kv) checks every KV read.

## Known limits

- At BF16 an exact copy of the KV cache is not enough: joining a different batch
  changes answers too. Whether batch size, padding or the neighbours' words
  cause it is not known yet, and the engine design depends on the answer.
- Workers sharing one Mac share one GPU, so cluster throughput measured there
  will not represent separate machines.
