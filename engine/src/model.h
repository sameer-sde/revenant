#pragma once
#include <string>
#include <unordered_map>
#include <vector>

#include <mlx/mlx.h>

#include "kv_cache.h"

namespace revenant {

struct Config {
  int layers, hidden, heads, kv_heads;
  float norm_eps, rope_base;
  bool tied_embeddings;

  static Config read(const std::string& model_dir);
};

// Qwen2. It uses the same operations in the same order as mlx-lm, because a
// different grouping can round differently.
class Model {
 public:
  Model(const std::string& model_dir, mlx::core::Dtype dtype);

  // tokens: [1, n]. Returns logits [1, n, vocabulary].
  mlx::core::array forward(const mlx::core::array& tokens, std::vector<KVCache>& cache) const;

  std::vector<KVCache> new_cache() const { return std::vector<KVCache>(config_.layers); }

 private:
  const mlx::core::array& weight(const std::string& name) const;
  mlx::core::array linear(const mlx::core::array& x, const std::string& name) const;
  mlx::core::array norm(const mlx::core::array& x, const std::string& name) const;
  mlx::core::array attention(const mlx::core::array& x, const std::string& name, KVCache& cache) const;
  mlx::core::array mlp(const mlx::core::array& x, const std::string& name) const;

  Config config_;
  std::unordered_map<std::string, mlx::core::array> weights_;
};

}  // namespace revenant
