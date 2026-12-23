// Tests for SlotCache. Each one runs even if an earlier one failed.
#include <functional>
#include <iostream>
#include <string>

#include "slot_cache.h"

namespace mx = mlx::core;
using mx::array;
using revenant::SlotCache;

static void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

static bool same(const array& a, const array& b) {
  return a.shape() == b.shape() && a.dtype() == b.dtype() && mx::array_equal(a, b).item<bool>();
}

constexpr int kHeads = 2, kSize = 4;

// Different numbers for every seed, and never 0, so mix-ups are visible.
static array numbers(int rows, int n, int seed) {
  const int count = rows * kHeads * n * kSize;
  return mx::reshape(mx::arange(1.0 + seed * 10000, 1.0 + seed * 10000 + count, 1.0, mx::float32), {rows, kHeads, n, kSize});
}

static array row_of(const array& a, int row) {
  return mx::take(a, mx::array({row}), 0);
}

static SlotCache three_requests() {
  SlotCache c(3, kHeads, kSize, mx::float32);
  c.place(0, numbers(1, 5, 1), numbers(1, 5, 2));
  c.place(1, numbers(1, 2, 3), numbers(1, 2, 4));
  c.place(2, numbers(1, 7, 5), numbers(1, 7, 6));
  return c;
}

static void starts_empty() {
  SlotCache c(3, kHeads, kSize, mx::bfloat16);
  check(c.rows() == 3, "rows() should be 3");
  for (int i = 0; i < 3; i++) check(c.length(i) == 0, "a new row should have length 0");
  std::vector<array> held;
  c.collect(held);
  check(held[0].dtype() == mx::bfloat16, "the cache should use the dtype it was given");
}

static void place_and_extract() {
  const auto c = three_requests();
  check(c.length(0) == 5 && c.length(1) == 2 && c.length(2) == 7, "lengths after place");
  const auto [k, v] = c.extract(1);
  check(same(k, numbers(1, 2, 3)), "extract should return the keys that were placed");
  check(same(v, numbers(1, 2, 4)), "extract should return the values that were placed");
  check(same(c.extract(2).first, numbers(1, 7, 5)), "other rows should be untouched");
}

static void offsets_are_the_lengths() {
  check(same(mx::astype(three_requests().offsets(), mx::int32), array({5, 2, 7}, mx::int32)), "offsets should be 5, 2, 7");
}

static void mask_shows_only_a_rows_own_tokens() {
  const auto m = three_requests().mask();
  check(m.shape() == mx::Shape{3, 1, 1, 8}, "mask shape should be [3, 1, 1, 8]");
  check(m.dtype() == mx::bool_, "mask should be bool");
  const auto count = mx::sum(mx::astype(m, mx::int32), std::vector<int>{1, 2, 3});
  check(same(count, array({6, 3, 8}, mx::int32)), "rows should see 6, 3 and 8 positions, their new token included");
  check(mx::take(mx::flatten(m), array(8)).item<bool>(), "row 1 should see position 0");
  check(!mx::take(mx::flatten(m), array(8 + 3)).item<bool>(), "row 1 should not see position 3");
}

static void append_writes_at_each_rows_own_position() {
  auto c = three_requests();
  const auto nk = numbers(3, 1, 7), nv = numbers(3, 1, 8);
  const auto [k, v] = c.append(nk, nv);
  check(k.shape() == mx::Shape{3, kHeads, 8, kSize}, "append should return the 8 positions in use");
  check(v.shape() == k.shape(), "keys and values should have the same shape");
  check(c.length(0) == 6 && c.length(1) == 3 && c.length(2) == 8, "every length should grow by 1");
  check(same(c.extract(1).first, mx::concatenate({numbers(1, 2, 3), row_of(nk, 1)}, 2)), "row 1 should hold its old keys, then the new one");
  check(same(c.extract(0).second, mx::concatenate({numbers(1, 5, 2), row_of(nv, 0)}, 2)), "row 0 should hold its old values, then the new one");
}

static void many_appends_grow_the_cache() {
  auto c = three_requests();
  for (int i = 0; i < 600; i++) {
    c.append(numbers(3, 1, 7), numbers(3, 1, 8));
    std::vector<array> held;
    c.collect(held);
    mx::eval(held);
  }
  check(c.length(2) == 607, "row 2 should have 607 tokens");
  check(same(mx::slice(c.extract(2).first, {0, 0, 0, 0}, {1, kHeads, 7, kSize}), numbers(1, 7, 5)), "growing should keep the old tokens");
}

static void a_long_request_fits() {
  SlotCache c(2, kHeads, kSize, mx::float32);
  c.place(1, numbers(1, 1000, 1), numbers(1, 1000, 2));
  check(same(c.extract(1).first, numbers(1, 1000, 1)), "a request longer than the starting space should fit");
}

static void a_row_can_be_reused() {
  auto c = three_requests();
  c.place(2, numbers(1, 3, 9), numbers(1, 3, 10));
  check(c.length(2) == 3 && same(c.extract(2).first, numbers(1, 3, 9)), "the new request should replace the old one");
  check(c.mask().shape(3) == 6, "the longest row is now row 0, with 5 tokens");
  c.clear(0);
  check(c.length(0) == 0, "clear should set the length to 0");
  c.append(numbers(3, 1, 7), numbers(3, 1, 8));
  check(same(c.extract(0).first, row_of(numbers(3, 1, 7), 0)), "a cleared row should start again at position 0");
  check(same(c.extract(1).first, mx::concatenate({numbers(1, 2, 3), row_of(numbers(3, 1, 7), 1)}, 2)), "other rows should be untouched");
}

static void rows_can_be_added() {
  auto c = three_requests();
  c.add_rows(2);
  check(c.rows() == 5 && c.length(4) == 0, "there should be 5 rows, the new ones empty");
  check(same(c.extract(2).first, numbers(1, 7, 5)), "old rows should be untouched");
  c.append(numbers(5, 1, 7), numbers(5, 1, 8));
  check(same(c.extract(4).first, row_of(numbers(5, 1, 7), 4)), "a new row should start at position 0");
}

int main() {
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"starts empty", starts_empty},
      {"place and extract", place_and_extract},
      {"offsets are the lengths", offsets_are_the_lengths},
      {"mask shows only a row's own tokens", mask_shows_only_a_rows_own_tokens},
      {"append writes at each row's own position", append_writes_at_each_rows_own_position},
      {"many appends grow the cache", many_appends_grow_the_cache},
      {"a long request fits", a_long_request_fits},
      {"a row can be reused", a_row_can_be_reused},
      {"rows can be added", rows_can_be_added},
  };
  int passed = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "pass  " << name << "\n";
      passed++;
    } catch (const std::exception& e) {
      std::cout << "FAIL  " << name << ": " << e.what() << "\n";
    }
  }
  std::cout << "\n" << passed << " of " << tests.size() << " passed\n";
  return passed == static_cast<int>(tests.size()) ? 0 : 1;
}
