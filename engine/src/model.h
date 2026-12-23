#pragma once
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <mlx/mlx.h>

#include "kv_cache.h"
#include "memory.h"
#include "slot_cache.h"

namespace revenant {

struct Config {
  int layers, hidden, heads, kv_heads, intermediate;
  float norm_eps, rope_base;
  bool tied_embeddings;

  static Config read(const std::string& model_dir);
};

// Qwen2. It uses the same operations in the same order as mlx-lm, because a
// different grouping can round differently.
class Model {
 public:
  Model(const std::string& model_dir, mlx::core::Dtype dtype);

  // One request, any number of tokens. tokens: [1, n]. Returns logits [1, m, vocabulary]
  // for the last m positions, which is all of them up to 128.
  //
  // Only the last one is needed, but one row alone uses another kernel, which rounds
  // differently. MLX computes this product in blocks of 64 rows, so keeping the last
  // block and the one before it gives the same bits as computing everything.
  mlx::core::array forward(const mlx::core::array& tokens, std::vector<KVCache>& cache) const;

  // Many requests, one token each. tokens: [rows, 1]. Returns logits [rows, 1, vocabulary].
  mlx::core::array forward(const mlx::core::array& tokens, std::vector<SlotCache>& cache) const;

  int vocabulary() const { return weight("model.embed_tokens.weight").shape(0); }

  // The shape of n tokens of cache as one block: [n, 2 * layers, heads, head size],
  // keys then values of every layer. Tokens come first, so a block can be cut or
  // joined between tokens as plain bytes.
  mlx::core::Shape block_shape(int n) const {
    return {n, 2 * config_.layers, config_.kv_heads, config_.hidden / config_.heads};
  }
  size_t block_bytes(int n) const {
    size_t size = dtype_.size();
    for (const int d : block_shape(n)) size *= d;
    return size;
  }
  mlx::core::Dtype dtype() const { return dtype_; }

  MemoryRule memory_rule(size_t limit, int min_rows) const {
    return {limit, block_bytes(1), vocabulary() * size_t(dtype_.size()), kReadingWork * config_.intermediate * dtype_.size(),
            config_.layers, min_rows};
  }

  std::vector<KVCache> new_cache() const { return std::vector<KVCache>(config_.layers); }
  std::vector<SlotCache> new_slots(int rows) const {
    return {static_cast<size_t>(config_.layers),
            SlotCache(rows, config_.kv_heads, config_.hidden / config_.heads, dtype_)};
  }

  static constexpr int kScoreBlock = 64;

 private:
  // Working memory for each prompt token, in widths of the MLP. Measured on an M4 with
  // Qwen2.5-1.5B: 6 to 9.
  static constexpr size_t kReadingWork = 10;

  // What a new token may look at: "", "causal" or "array" with a mask.
  struct Mask {
    std::string mode;
    std::optional<mlx::core::array> array;
  };

  template <typename Cache>
  mlx::core::array run(const mlx::core::array& tokens, std::vector<Cache>& cache, const Mask& mask) const;
  template <typename Cache>
  mlx::core::array attention(const mlx::core::array& x, const std::string& name, Cache& cache, const Mask& mask) const;

  const mlx::core::array& weight(const std::string& name) const;
  mlx::core::array linear(const mlx::core::array& x, const std::string& name) const;
  mlx::core::array norm(const mlx::core::array& x, const std::string& name) const;
  mlx::core::array mlp(const mlx::core::array& x, const std::string& name) const;

  Config config_;
  mlx::core::Dtype dtype_;
  std::unordered_map<std::string, mlx::core::array> weights_;
};

}  // namespace revenant
