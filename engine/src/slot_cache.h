#pragma once
#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "memory.h"

namespace revenant {

// KV cache of one layer for MANY requests.
//
//   row 0   A A A A A . . .      length 5
//   row 1   B B . . . . . .      length 2
//   row 2   C C C C C C C .      length 7
//
// Every request starts at position 0 of its row, so no other request can shift
// it. Unused space (.) is at the end and hidden by the mask. This is what keeps
// answers identical in any batch of the same size group.
//
// The Python version is SlotCache in experiments/fix_experiment.py.
class SlotCache {
 public:
  using array = mlx::core::array;

  SlotCache(int rows, int heads, int head_size, mlx::core::Dtype dtype) {
    lengths_.assign(rows, 0);
    const mlx::core::Shape shape = {rows, heads, kGrow, head_size};
    keys_ = mlx::core::zeros(shape, dtype);
    values_ = mlx::core::zeros(shape, dtype);
  }

  int rows() const { return static_cast<int>(lengths_.size()); }
  int length(int row) const { return lengths_.at(row); }
  int capacity() const { return keys_->shape(2); }  // tokens that fit in a row

  // Add empty rows at the end.
  void add_rows(int n) {
    namespace mx = mlx::core;
    mx::Shape extra = keys_->shape();
    extra[0] = n;
    const auto space = mx::zeros(extra, keys_->dtype());
    keys_ = mx::concatenate({*keys_, space}, 0);
    values_ = mx::concatenate({*values_, space}, 0);
    lengths_.resize(lengths_.size() + n, 0);
  }

  // Keep only these rows, in this order, followed by empty ones, and no more length
  // than they need now. Gives memory back once the result is computed.
  void compact(const std::vector<int>& keep, int rows) {
    namespace mx = mlx::core;
    std::vector<int> lengths;
    for (const int row : keep) lengths.push_back(lengths_.at(row));
    lengths.resize(rows, 0);
    const int longest = *std::max_element(lengths.begin(), lengths.end());
    const mx::Shape shape = {rows, keys_->shape(1), MemoryRule::round_up(longest), keys_->shape(3)};
    for (auto* store : {&keys_, &values_}) {
      auto fresh = mx::zeros(shape, (*store)->dtype());
      for (size_t i = 0; i < keep.size(); i++) {
        const int n = lengths[i], to = i;
        const mx::Shape a = {keep[i], 0, 0, 0}, b = {keep[i] + 1, shape[1], n, shape[3]};
        const mx::Shape c = {to, 0, 0, 0}, d = {to + 1, shape[1], n, shape[3]};
        fresh = mx::slice_update(fresh, mx::slice(**store, a, b), c, d);
      }
      *store = fresh;
    }
    lengths_ = std::move(lengths);
  }

  // Make the block at least this big. Returns whether it had to grow.
  bool reserve(int rows, int length) {
    const bool grows = rows > this->rows() || length > capacity();
    if (rows > this->rows()) add_rows(rows - this->rows());
    make_space(length);
    return grows;
  }

  int longest() const { return *std::max_element(lengths_.begin(), lengths_.end()); }

  // Put a request into a row, from position 0. Whatever was there is replaced.
  // keys and values: [1, heads, n, head_size].
  void place(int row, const array& keys, const array& values) {
    const int n = keys.shape(2);
    make_space(n);
    write_row(keys_, row, keys);
    write_row(values_, row, values);
    lengths_.at(row) = n;
  }

  // Forget a row's request. The row can be used again.
  void clear(int row) {
    // The mask hides the old tokens and the next request overwrites them.
    lengths_.at(row) = 0;
  }

  // Copy a row's request out, exactly its length: [1, heads, length, head_size].
  std::pair<array, array> extract(int row) const {
    return {read_row(*keys_, row), read_row(*values_, row)};
  }

  // Positions from..to of a row, not computed yet: [1, heads, to - from, head_size].
  std::pair<array, array> range(int row, int from, int to) const {
    const mlx::core::Shape a = {row, 0, from, 0};
    const mlx::core::Shape b = {row + 1, keys_->shape(1), to, keys_->shape(3)};
    return {mlx::core::slice(*keys_, a, b), mlx::core::slice(*values_, a, b)};
  }

  // The position of each row's next token, for the rotary embedding: [rows].
  array offsets() const {
    return array(lengths_.data(), {rows()}, mlx::core::int32);
  }

  // What each row's next token may look at: [rows, 1, 1, longest + 1], true for
  // positions 0 to length(row). That includes the new token itself.
  // Call it BEFORE append.
  array mask() const {
    namespace mx = mlx::core;
    const auto positions = mx::reshape(mx::arange(longest() + 1), {1, -1});
    const auto last = mx::reshape(offsets(), {-1, 1});
    return mx::reshape(mx::less_equal(positions, last), {rows(), 1, 1, -1});
  }

  // Add one token to every row, each at its own next position.
  // keys and values: [rows, heads, 1, head_size].
  // Returns everything stored, cut to the new longest row.
  std::pair<array, array> append(const array& keys, const array& values) {
    namespace mx = mlx::core;
    const int used = longest() + 1;
    make_space(used);

    const auto at = mx::broadcast_to(mx::reshape(offsets(), {-1, 1, 1, 1}), keys.shape());
    keys_ = mx::put_along_axis(*keys_, at, keys, 2);
    values_ = mx::put_along_axis(*values_, at, values, 2);
    for (int& n : lengths_) {
      n++;
    }

    const mx::Shape from = {0, 0, 0, 0};
    const mx::Shape to = {rows(), keys.shape(1), used, keys.shape(3)};
    return {mx::slice(*keys_, from, to), mx::slice(*values_, from, to)};
  }

  // Compute what is stored now, so the graph does not grow with every token.
  void collect(std::vector<array>& out) const {
    out.push_back(*keys_);
    out.push_back(*values_);
  }

 private:
  static constexpr int kGrow = MemoryRule::kGrow;

  // Make sure `needed` positions fit. All rows share one block, so all grow.
  void make_space(int needed) {
    namespace mx = mlx::core;
    const int have = keys_->shape(2);
    if (needed <= have) {
      return;
    }
    mx::Shape extra = keys_->shape();
    extra[2] = (needed - have + kGrow - 1) / kGrow * kGrow;  // round up
    const auto space = mx::zeros(extra, keys_->dtype());
    keys_ = mx::concatenate({*keys_, space}, 2);
    values_ = mx::concatenate({*values_, space}, 2);
  }

  static void write_row(std::optional<array>& store, int row, const array& x) {
    const mlx::core::Shape from = {row, 0, 0, 0};
    const mlx::core::Shape to = {row + 1, x.shape(1), x.shape(2), x.shape(3)};
    store = mlx::core::slice_update(*store, x, from, to);
  }

  array read_row(const array& store, int row) const {
    return mlx::core::slice(store, {row, 0, 0, 0}, {row + 1, store.shape(1), lengths_.at(row), store.shape(3)});
  }

  std::optional<array> keys_, values_;
  std::vector<int> lengths_;
};

}  // namespace revenant
