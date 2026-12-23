# Engine

The C++ serving engine, built on MLX's C++ library.

**Now:** serves many requests together in batches of 6 to 15 rows, and can save a
request and continue it in another engine.
**Next:** an HTTP server with streaming, then a memory limit.

## Build

Needs CMake 3.25+, a C++20 compiler and the Python environment from the main
README, active. MLX's C++ library is taken from that environment.

```bash
cmake -S engine -B engine/build
cmake --build engine/build -j
```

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
  meanwhile. At most one prompt is read per step.
- A batch has 6 to 15 rows. A finished request leaves a spare row, cleared after
  every step. The batch goes back to 6 rows when nobody is left.
- When all 15 rows are taken, requests wait, first come, first served.
- If the first in line has waited 200 steps (about 10 seconds with 15 rows), the
  newest running request is paused to let it in. The paused request keeps its full
  cache and gets the next free row, ahead of everyone.
- Never paused: the oldest request, one that was paused before, and one that got its
  row through a pause. Only one request is paused at a time, so paused caches cannot
  pile up in memory.

This handles a shortage of rows, not of memory. The engine has no memory limit yet.

## Files

| File | What it does |
|---|---|
| `src/kv_cache.h` | KV cache of one layer, for reading one prompt |
| `src/slot_cache.h` | KV cache of one layer, for many requests |
| `src/engine.h`, `src/engine.cpp` | The scheduler, and saving and resuming requests |
| `src/model.h`, `src/model.cpp` | Qwen2: loading and the forward pass |
| `src/main.cpp` | Command line for one request |
| `compare.py` | Compares tokens and scores with mlx-lm |
| `crash_test.py`, `tests/crash_test.cpp` | Exact answers after a simulated crash |
| `tests/` | Tests of the slot cache and the scheduler |
