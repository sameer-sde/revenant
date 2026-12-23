# Router

Stands between users and workers (`revenant_server`). If a worker is lost in the middle
of an answer, another one continues it after the last token the user got.

## Build and run

Needs Go 1.22+ and the [engine](../engine/README.md), built. On a 16 GB Mac, two
workers with Qwen2.5-1.5B fit, at about 3 GB each.

```bash
(cd router && go build -o router .)

MODEL=$(python engine/chat.py --where)
engine/build/revenant_server --model "$MODEL" --port 8081
engine/build/revenant_server --model "$MODEL" --port 8082
router/router --workers http://127.0.0.1:8081,http://127.0.0.1:8082
```

Each of the last three needs its own terminal. The router speaks the same language as a
worker, so `python engine/chat.py` works with it unchanged.

## See it happen

```bash
python router/demo.py
```

One window: it starts two workers and a router, asks for a story, kills the worker that
is answering with `kill -9`, and lets the other one finish. Then it asks again without a
crash and compares the two answers.

## The crash test

```bash
python router/crash_test.py --quick
```

Starts two workers and a router as separate processes, and loses a worker in the middle
of several answers: by `kill -9`, and by freezing it until after it was given up on.
Every user's tokens are compared with the answer they get when nothing goes wrong.

## How a lost worker is noticed

| What happened | How the router knows | When |
|---|---|---|
| The process died | Its connection closes | At once |
| It is frozen, or the network broke | It shows no progress | After 5 seconds |

A worker can be healthy and still send no tokens for long, while a request waits, is
paused or is replayed. So workers also send a sign of life every half second, but only
if the engine itself has moved on. Reading a long prompt is the one thing that can keep
a healthy worker silent, and 5 seconds leaves room for it.

`--silence` cannot be set below 2 seconds. In a test at 0.5, healthy workers were given up
on, their work moved, and the extra load caused more of the same until requests failed.

## How a worker that wakes up is kept out

Every attempt has its own connection and its own reader. When the router moves on, it
stops listening to the old attempt before it starts the next, so late tokens have no way
to reach the user. It also closes the connection, which tells the old worker to stop,
but that only saves work: nothing depends on the message arriving.

## Other rules

- New requests go to the worker with the fewest.
- A request that loses 5 workers fails. Otherwise one that crashes the engine would take
  down every worker in turn.
- A wrong request is not tried again elsewhere. A full worker is not treated as lost.
- Half a line from a dying worker is thrown away.

## Not done yet

- If the **router** crashes, the answers it was handling are lost.
- Moving means replaying the delivered tokens one by one, so the pause grows with the
  answer. Copies of the KV cache would shorten it.
