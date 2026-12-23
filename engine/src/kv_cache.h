#pragma once
#include <optional>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

namespace revenant {

// KV cache of one layer for ONE request. Used to read a prompt, which is always
// done alone and in one pass. SlotCache takes over from there.
class KVCache {
 public:
  int length() const { return length_; }

  // The position of the next token, for the rotary embedding.
  int offsets() const { return length_; }

  // The stored keys and values, exactly their length.
  std::pair<mlx::core::array, mlx::core::array> contents() const { return {used(*keys_), used(*values_)}; }

  // Append keys and values of shape [1, heads, new tokens, head size] and
  // return everything stored so far.
  std::pair<mlx::core::array, mlx::core::array> append(
      const mlx::core::array& keys, const mlx::core::array& values) {
    const int end = length_ + keys.shape(2);
    write(keys_, keys, end);
    write(values_, values, end);
    length_ = end;
    return {used(*keys_), used(*values_)};
  }

  // Compute what is stored now, so the graph does not grow with every token.
  void collect(std::vector<mlx::core::array>& out) const {
    if (keys_) {
      out.push_back(*keys_);
      out.push_back(*values_);
    }
  }

 private:
  static constexpr int kGrow = 256;

  void write(std::optional<mlx::core::array>& store, const mlx::core::array& x, int end) {
    namespace mx = mlx::core;
    const int have = store ? store->shape(2) : 0;
    if (end > have) {
      mx::Shape extra = x.shape();
      extra[2] = (end - have + kGrow - 1) / kGrow * kGrow;
      auto space = mx::zeros(extra, x.dtype());
      store = store ? mx::concatenate({*store, space}, 2) : space;
    }
    const mx::Shape from = {0, 0, length_, 0}, to = {x.shape(0), x.shape(1), end, x.shape(3)};
    store = mx::slice_update(*store, x, from, to);
  }

  mlx::core::array used(const mlx::core::array& a) const {
    return mlx::core::slice(a, {0, 0, 0, 0}, {a.shape(0), a.shape(1), length_, a.shape(3)});
  }

  std::optional<mlx::core::array> keys_, values_;
  int length_ = 0;
};

}  // namespace revenant
