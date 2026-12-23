# Engine

The C++ serving engine, built on MLX's C++ library.

**Now:** loads Qwen2 and answers one request at a time.
**Next:** the slot KV cache, then a scheduler that keeps batches at 6 to 15 rows.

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

## Files

| File | What it does |
|---|---|
| `src/kv_cache.h` | KV cache of one layer, for one request |
| `src/model.h`, `src/model.cpp` | Qwen2: loading and the forward pass |
| `src/main.cpp` | Command line and the generation loop |
| `compare.py` | Compares tokens and scores with mlx-lm |
