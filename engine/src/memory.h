#pragma once
#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>

namespace revenant {

// How much memory requests need, counted at the FINAL size of every answer: the prompt
// plus max_tokens. A request that is let in can then never run out of memory later.
// It covers the caches and the reading of a prompt. The weights are not included.
struct MemoryRule {
  size_t limit;            // bytes, 0 for no limit
  size_t bytes_per_token;  // of cache
  size_t bytes_per_scores; // one score for every word of the vocabulary
  size_t bytes_of_work;    // for each token of a prompt while it is read
  int layers;
  int min_rows;            // a batch is never smaller, even for one request

  static constexpr int kGrow = 256;  // caches grow in steps of this many tokens
  static int round_up(int tokens) { return (std::max(tokens, 1) + kGrow - 1) / kGrow * kGrow; }

  // Every row is as long as the longest one. When the batch grows, one layer at a time
  // is copied to a bigger place.
  size_t cache(int rows, int longest) const {
    const size_t all = size_t(std::max(rows, min_rows)) * round_up(longest) * bytes_per_token;
    return all + all / layers;
  }

  // Reading a prompt fills a cache of its own and needs room to work. Scores are only
  // computed for the last positions, see Model::forward.
  size_t reading(int prompt) const {
    return round_up(prompt) * bytes_per_token + prompt * bytes_of_work + std::min(prompt, 128) * bytes_per_scores;
  }

  // With nobody else here. What does not fit now would never fit.
  size_t alone(int prompt, int max_tokens) const { return cache(1, prompt + max_tokens) + reading(prompt); }

  // Why a request can never run here, or nothing if it can.
  std::string too_long(int prompt, int max_tokens) const {
    if (limit == 0 || alone(prompt, max_tokens) <= limit) return "";
    std::ostringstream why;
    why << std::fixed << std::setprecision(2) << "too long: " << prompt << " prompt tokens and " << max_tokens
        << " new ones need " << alone(prompt, max_tokens) / 1e9 << " GB, and the limit is " << limit / 1e9 << " GB";
    return why.str();
  }
};

}  // namespace revenant
