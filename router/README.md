# Router

Stands between users and workers (`revenant_server`). If a worker is lost in the middle
of an answer, another one continues it after the last token the user got.

## Build and run

Needs Go 1.25+ and the [engine](../engine/README.md), built. On a 16 GB Mac, two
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
crash and compares the two answers. `--crash router` kills the router instead.

## The crash test

```bash
python router/crash_test.py --quick
```

Starts two workers and a router as separate processes, and loses something in the middle
of several answers: a worker by `kill -9`, a worker by freezing it until after it was
given up on, the router, or the router and a worker at the same moment.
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

## If the router dies

The router keeps nothing that has to survive. The client asks again with the prompt and
the tokens it has, at the same router once it is back or at another one, and gets the
rest. [`client.py`](client.py) does this. It takes one address or several.

- The router sends a sign of life every second when there is no token to send, so a client
  can tell a frozen router (5 seconds without anything) from one that is waiting.
- The client names its request with a `key`. Workers keep the cache copies of an answer
  that was cut off for 30 seconds, and the next router asks which worker has them.
- Several routers can run side by side. They know nothing of each other.

A client that does not ask again, such as `curl`, loses the rest of its answer. Why there
is no record on disk is explained in [the design](../docs/DESIGN.md).

## Thousands of simulated crashes

```bash
go test -run 'TestSimulation$' -v .
SIM_SEEDS=20000 go test -timeout 60m -run 'TestSimulation$' -v .
```

This router, with its real HTTP code, runs on a fake clock and a fake network. Workers and
routers are killed, frozen, cut off or lose power at moments chosen by a seed. The workers
have no model. As in [Phantom](https://github.com/sameer-sde/phantom-kv), their cache holds
a tag for each token, and the next token is a hash of every tag that is read. A wrong cache
is noticed when it is read, even if the words would have been right, and no rounding is
involved. The first 9,000 seeds: 49,362 answers, 0 wrong.

```bash
python plant_bugs.py
```

This puts bugs in on purpose, to see if the simulation would notice. 400 seeds each:

| Planted bug | Failing seeds | Mostly noticed as |
|---|---|---|
| none | **0** | |
| The old worker is still heard | 12 | other words |
| One entry of a cache copy is wrong | 145 | wrong cache read |
| A word is lost in the move | 150 | a word is missing |
| A word is sent twice in the move | 212 | a word came twice |
| Copies of another question are used | 2 | wrong cache read, the words were right |
| A silent worker is never given up on | 43 | never finished |

**It found a real bug.** Copies were matched by key and by the words of the answer, but not by
the question. Two requests with the same key could share a cache. It is fixed, and is now
one of the planted bugs.

**What it does not cover:** the workers follow the rules of the C++ engine, but are not its
code. The client is a copy of `client.py` in Go. A seed replays the same way almost always,
but not every time: if two things happen in the same instant, Go picks one at random.

## How a worker that wakes up is kept out

Every attempt has its own connection and its own reader. When the router moves on, it
stops listening to the old attempt before it starts the next, so late tokens have no way
to reach the user. It also closes the connection, which tells the old worker to stop,
but that only saves work: nothing depends on the message arriving.

## Copies of the cache

A new worker can always rebuild the cache: it reads the prompt again in one pass and
replays the delivered tokens one at a time. That is exact, but slow for a long answer.

So every 32 tokens, a worker sends the new part of the cache to a standby, chosen by the
router. If the worker is lost, the standby continues and replays only what came after the
last copy, about 16 tokens on average.

- **Only new entries are sent.** Old ones never change. With Qwen2.5-1.5B at BF16 that is
  about 29 KB per token, or 0.9 MB per copy, whether the answer has 100 tokens or 3000.
- **The prompt is not sent.** Reading it again gives exactly the same cache.
- **The tokens are the truth, and a copy is only a shortcut.** It is used if its checksum
  is right, it follows the ones before it without a gap, and its tokens are the ones the
  user got. Anything else is replayed. A bad copy makes recovery slower, never wrong.
- **A copy can be ahead of the user,** when the worker died with tokens still on their
  way. The extra entries are cut off.
- **The engine never waits for a copy to be sent.** Making one does take a moment.

Attempt numbers are not needed here. Recovery is exact, so a copy from an old attempt with
the right tokens holds the same bits as one from the new attempt.

`--copies=false` turns this off.

## Other rules

- New requests go to the worker with the fewest.
- A request that loses 5 workers fails. Otherwise one that crashes the engine would take
  down every worker in turn.
- A wrong request is not tried again elsewhere. A full worker is not treated as lost.
- Half a line from a dying worker is thrown away.

## Not done yet

- If a standby is lost, no new one is chosen until the answer moves. That answer would
  be replayed from its last usable copy.
- A worker keeps at most 1 GB of copies for others.
- A worker connects to whatever standby address it is given, so only the router should be
  able to reach the workers. They listen on 127.0.0.1 by default.
