# Engine

The C++ serving engine, built on MLX's C++ library.

**Now:** serves many requests together in batches of 6 to 15 rows, and can save a
request and continue it in another engine. An HTTP server streams the answers.
The [router](../router/README.md) puts several of these servers behind one address.

## Build

Needs CMake 3.25+, a C++20 compiler and the Python environment from the main
README, active. MLX's C++ library is taken from that environment.

```bash
cmake -S engine -B engine/build
cmake --build engine/build -j
```

## Chat with it

```bash
engine/build/revenant_server --model "$(python engine/chat.py --where)"
```

Then, in another terminal:

```bash
python engine/chat.py
```

## Server

`POST /generate` takes token ids, not text, and streams one JSON object per line.
The router will handle text. Recovery needs the exact tokens anyway.

| Field | Meaning |
|---|---|
| `prompt` | Token ids |
| `max_tokens` | Default 200. Prompt and answer together can be at most 4095, where MLX changes its attention code |
| `stop` | Token ids that end the answer |
| `key`, `backup` | Set by the [router](../router/README.md): send copies of the cache to another worker |
| `delivered` | Tokens the user already has. They are replayed, and only new ones are sent. This is how an answer continues after a crash |

`GET /health` shows how many requests are running and waiting.

- A request can be silent for long while it waits, is paused or is replayed, so
  `{"step": 812}` is sent every half second, but only if the engine has moved on.
- One thread owns the engine. Connections only pass it messages.
- When a user leaves, their request is cancelled and its row is freed.
- The engine never waits for a slow reader. Unsent tokens are kept, which is cheap: a
  few bytes each, against about 29 KB of cache. A reader who takes nothing for 10
  seconds once the network buffers are full is dropped.
- More than 100 waiting requests: new ones get error 503.

## Check it against Python

```bash
python engine/compare.py --quick
```

Every prompt should show the same tokens and identical scores.

## Check that answers survive a crash

```bash
python engine/crash_test.py --quick
```

One engine answers a prompt with 3 others. The request is saved after 40 tokens and
continues in a second engine, next to different requests. Every row marked `same`
should show 0 changed and 0 scores moved. `--pause` also pauses the request once in
the second engine. The crash is simulated: both engines run
in one process.

## How requests are scheduled

- A prompt is read alone, in one pass, then placed in a free row. The others pause
  meanwhile. At most one prompt is read per step, see
  [below](#new-users-and-running-answers) for how often everyone gets a token.
- A batch has 6 to 15 rows. A finished request leaves a spare row, cleared after
  every step. The batch goes back to 6 rows when nobody is left.
- When all 15 rows are taken, requests wait, first come, first served. Answers that a
  crash cut off on another worker go before those that have not started.
- If the first in line has waited 200 steps (about 10 seconds with 15 rows), the
  newest running request is paused to let it in. The paused request keeps its full
  cache and gets the next free row, ahead of everyone.
- Never paused: the oldest request, one that was paused before, and one that got its
  row through a pause. Only one request is paused at a time, so paused caches cannot
  pile up in memory.

## New users and running answers

Every prompt is read alone, or the shape of the computation would depend on who else
arrived. Up to 4 are read in a row (at most 512 tokens together, or one longer prompt),
and each first token goes out at once. Then everyone who is running gets a token.

## When memory is short

The server's `--memory-gb` (default 2) limits the caches and the reading of prompts. It
does not cover the weights, or copies kept for other workers (at most 1 GB).

- Every row is as long as the longest request, so one long chat makes all rows long.
  With Qwen2.5-1.5B, 15 rows of 4,096 tokens take 1.8 GB.
- The first in line gets in once everyone's full answer fits: prompt plus `max_tokens`,
  with at least 6 rows, plus what reading its prompt takes, up to 0.9 GB for 4,000 tokens.
- Until then nobody new overtakes it. The others finish, nobody new gets in, and room appears.
- When it gets in, finished rows and unused length are squeezed out of the batch.
- Nobody is paused for memory. A request that would not fit even alone is refused at once.

```bash
python engine/memory_test.py
```

This checks on the real model that a long chat waits its turn, that no answer changes, and
that the memory really used stays under the limit.

## Compare the speed with mlx-lm

```bash
python engine/speed_test.py --quick
```

Runs this server and mlx-lm's own, one after the other, with the same questions and the
same number of users. What was done to keep it fair is explained in the file.

## Files

| File | What it does |
|---|---|
| `src/kv_cache.h` | KV cache of one layer, for reading one prompt |
| `src/slot_cache.h` | KV cache of one layer, for many requests |
| `src/engine.h`, `src/engine.cpp` | The scheduler, and saving and resuming requests |
| `src/model.h`, `src/model.cpp` | Qwen2: loading and the forward pass |
| `src/main.cpp` | Command line for one request |
| `src/memory.h` | How much memory requests need |
| `src/server.cpp` | HTTP server |
| `src/copies.h` | Cache copies between workers |
| `chat.py` | Chat in the terminal |
| `compare.py` | Compares tokens and scores with mlx-lm |
| `crash_test.py`, `tests/crash_test.cpp` | Exact answers after a simulated crash |
| `speed_test.py` | Speed next to mlx-lm |
| `memory_test.py` | A long chat under a memory limit |
| `tests/` | Tests of the slot cache and the scheduler |
