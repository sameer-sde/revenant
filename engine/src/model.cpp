#include "model.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace mx = mlx::core;

namespace revenant {

Config Config::read(const std::string& model_dir) {
  std::ifstream file(model_dir + "/config.json");
  if (!file) {
    throw std::runtime_error("no config.json in " + model_dir);
  }
  const auto j = nlohmann::json::parse(file);
  // Refuse what is not implemented instead of giving wrong answers.
  if (j.value("model_type", "") != "qwen2") {
    throw std::runtime_error("only qwen2 models are supported");
  }
  if (j.contains("rope_scaling") && !j["rope_scaling"].is_null()) {
    throw std::runtime_error("rope_scaling is not supported");
  }
  if (j.contains("quantization")) {
    throw std::runtime_error("quantized models are not supported");
  }
  return {
      .layers = j.at("num_hidden_layers"),
      .hidden = j.at("hidden_size"),
      .heads = j.at("num_attention_heads"),
      .kv_heads = j.at("num_key_value_heads"),
      .intermediate = j.at("intermediate_size"),
      .norm_eps = j.at("rms_norm_eps"),
      .rope_base = j.at("rope_theta"),
      .tied_embeddings = j.at("tie_word_embeddings"),
  };
}

Model::Model(const std::string& model_dir, mx::Dtype dtype) : config_(Config::read(model_dir)), dtype_(dtype) {
  std::vector<mx::array> all;
  for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
    if (entry.path().extension() != ".safetensors") {
      continue;
    }
    for (auto& [name, value] : mx::load_safetensors(entry.path().string()).first) {
      auto w = mx::issubdtype(value.dtype(), mx::floating) ? mx::astype(value, dtype) : value;
      all.push_back(w);
      weights_.insert_or_assign(name, w);
    }
  }
  if (all.empty()) {
    throw std::runtime_error("no .safetensors files in " + model_dir);
  }
  mx::eval(all);
}

const mx::array& Model::weight(const std::string& name) const {
  const auto it = weights_.find(name);
  if (it == weights_.end()) {
    throw std::runtime_error("missing weight: " + name);
  }
  return it->second;
}

mx::array Model::linear(const mx::array& x, const std::string& name) const {
  const auto w = mx::transpose(weight(name + ".weight"));
  const auto bias = weights_.find(name + ".bias");
  return bias == weights_.end() ? mx::matmul(x, w) : mx::addmm(bias->second, x, w);
}

mx::array Model::norm(const mx::array& x, const std::string& name) const {
  return mx::fast::rms_norm(x, weight(name + ".weight"), config_.norm_eps);
}

template <typename Cache>
mx::array Model::attention(const mx::array& x, const std::string& name, Cache& cache, const Mask& mask) const {
  const int batch = x.shape(0), n = x.shape(1);
  const int head_size = config_.hidden / config_.heads;

  auto split = [&](const mx::array& a, int heads) {
    return mx::transpose(mx::reshape(a, {batch, n, heads, head_size}), {0, 2, 1, 3});
  };
  auto rotate = [&](const mx::array& a) {
    return mx::fast::rope(a, head_size, false, config_.rope_base, 1.0f, cache.offsets());
  };

  const auto queries = rotate(split(linear(x, name + ".q_proj"), config_.heads));
  const auto new_keys = rotate(split(linear(x, name + ".k_proj"), config_.kv_heads));
  const auto new_values = split(linear(x, name + ".v_proj"), config_.kv_heads);
  const auto [keys, values] = cache.append(new_keys, new_values);

  const float scale = std::pow(static_cast<double>(head_size), -0.5);
  const auto out = mx::fast::scaled_dot_product_attention(
      queries, keys, values, scale, /* window_size = */ -1, mask.mode, mask.array);
  return linear(mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {batch, n, config_.hidden}), name + ".o_proj");
}

mx::array Model::mlp(const mx::array& x, const std::string& name) const {
  const auto gate = linear(x, name + ".gate_proj");
  const auto up = linear(x, name + ".up_proj");
  return linear(mx::multiply(mx::multiply(gate, mx::sigmoid(gate)), up), name + ".down_proj");
}

template <typename Cache>
mx::array Model::run(const mx::array& tokens, std::vector<Cache>& cache, const Mask& mask) const {
  const auto& embeddings = weight("model.embed_tokens.weight");
  auto h = mx::take(embeddings, tokens, 0);
  for (int i = 0; i < config_.layers; i++) {
    const std::string layer = "model.layers." + std::to_string(i);
    h = mx::add(h, attention(norm(h, layer + ".input_layernorm"), layer + ".self_attn", cache[i], mask));
    h = mx::add(h, mlp(norm(h, layer + ".post_attention_layernorm"), layer + ".mlp"));
  }
  h = norm(h, "model.norm");
  if (const int n = h.shape(1); n > 2 * kScoreBlock) {
    const int from = ((n - 1) / kScoreBlock - 1) * kScoreBlock;
    h = mx::slice(h, {0, from, 0}, {h.shape(0), n, h.shape(2)});
  }
  return config_.tied_embeddings ? mx::matmul(h, mx::transpose(embeddings)) : linear(h, "lm_head");
}

mx::array Model::forward(const mx::array& tokens, std::vector<KVCache>& cache) const {
  // A single new token may look at everything before it, so it needs no mask.
  return run(tokens, cache, {tokens.shape(1) > 1 ? "causal" : "", std::nullopt});
}

mx::array Model::forward(const mx::array& tokens, std::vector<SlotCache>& cache) const {
  // Every layer holds the same lengths, so one mask serves them all.
  return run(tokens, cache, {"array", cache.at(0).mask()});
}

}  // namespace revenant
