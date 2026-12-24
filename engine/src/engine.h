#pragma once
#include <deque>
#include <optional>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "memory.h"
#include "model.h"
#include "slot_cache.h"

namespace revenant {

struct Request {
  int id;
  std::vector<int> prompt;
  int max_tokens;
  std::vector<int> stop;
};

// Everything needed to continue a request somewhere else.
//
// The cache holds the prompt and all delivered tokens except the last, which was
// sent to the user but not fed back yet. An empty cache is fine too: the prompt is
// read again and the delivered tokens are replayed one at a time. `block` shortens
// that. It holds the cache of the first few delivered tokens, without the prompt.
struct Saved {
  Request request;
  std::vector<int> delivered;
  std::vector<std::pair<mlx::core::array, mlx::core::array>> cache;  // one per layer
  std::optional<mlx::core::array> block;  // see Model::block_shape
};

// The cache of delivered tokens from..from + n, to be kept somewhere else.
struct Copy {
  int id;
  int from;
  std::vector<int> tokens;
  mlx::core::array block;
};

struct Output {
  int id;
  int token;
  bool done;
  mlx::core::array scores;  // [vocabulary], float32
};

// Serves many requests together and keeps every answer exact.
//
//  - A prompt is read alone, in one pass, then placed in a free row.
//  - The batch always has min_rows to max_rows rows. The defaults are one size
//    group of MLX 0.33 on M3 and later chips. Leaving it changes answers.
//  - A finished request leaves a spare row behind. Spare rows are cleared after
//    every step, so they never grow.
//  - When all rows are taken, requests wait, first come, first served. Answers that a
//    crash cut off go before those that have not started: someone is reading them.
//  - If the first in line has waited `pause_after` steps, the newest running
//    request is paused to let it in. See find_victim for who is safe.
//  - A paused request keeps its full cache and gets the next free row, ahead of
//    everyone. Only one request is paused at a time, so that memory is bounded.
//  - With a memory limit, the first in line also waits until it fits, and nobody
//    overtakes it. Nobody new gets in then, so the others finish and make room.
//    Nobody is paused for memory. See memory.h for what is counted.
//
// Waiting is counted in steps, not seconds, so a run can be repeated exactly.
class Engine {
 public:
  static constexpr int kMinRows = 6, kMaxRows = 15, kPauseAfter = 200;
  // How many prompts are read before the running answers get a token.
  static constexpr int kReadsInARow = 4, kReadTokensInARow = 512;

  explicit Engine(const Model& model, int min_rows = kMinRows, int max_rows = kMaxRows, int pause_after = kPauseAfter,
                  size_t memory_limit = 0);

  // Both throw if the request could never fit in the memory limit.
  void submit(Request request);
  void resume(Saved saved);
  Saved save(int id) const;  // the request keeps running here

  // Forget a request, wherever it is. Returns false if it is not here.
  bool cancel(int id);

  // Let in at most one request, then give every running one a step.
  std::vector<Output> step();

  // New cache entries of every request that has at least `every` of them. Entries
  // never change once written, so each is copied once. The prompt is left out: it can
  // be read again in one pass, with exactly the same result.
  std::vector<Copy> copy_new(int every);

  int rows() const { return static_cast<int>(rows_.size()); }
  int running() const;
  int waiting() const { return static_cast<int>(waiting_.size()); }
  std::optional<int> paused() const;  // id of the paused request
  // What the caches of the batch take now.
  size_t cache_bytes() const { return size_t(rows()) * cache_.at(0).capacity() * rule_.bytes_per_token; }
  bool idle() const { return running() == 0 && waiting_.empty() && !paused_; }

 private:
  struct Row {
    Request request;
    std::vector<int> delivered;
    size_t fed;         // how many delivered tokens the cache already holds
    long arrival;       // smaller came earlier
    bool can_be_paused;
    size_t copied = 0;  // how many of them copy_new has returned
  };
  struct Waiting {
    Saved saved;
    long arrival;
    long since;  // the step it started waiting
    bool can_be_paused = true;
    size_t copied = 0;
  };

  void start(int rows);
  void shrink_if_empty();
  size_t extra_bytes(const Waiting& next, int leaving) const;
  int final_length(const Waiting& next, int leaving) const;
  bool fits(const Waiting& next, int leaving = -1) const;
  int find_row(const Waiting& next);
  void compact(int rows);
  void grow(int rows, int length);
  void free_row(int i);
  int find_victim() const;
  Saved save_row(int i) const;
  bool let_someone_in(std::vector<Output>& out);
  mlx::core::array read_prompt(const std::vector<int>& prompt, std::vector<KVCache>& cache) const;
  void admit(Waiting next, int at, std::vector<Output>& out);
  Output deliver(Row& row, int token, mlx::core::array scores) const;

  const Model& model_;
  const int min_rows_, max_rows_, pause_after_;
  const MemoryRule rule_;
  int reads_ = 0, read_tokens_ = 0;  // since the last token for everyone
  long steps_ = 0, arrivals_ = 0;
  std::vector<std::optional<Row>> rows_;
  std::vector<SlotCache> cache_;  // one per layer
  std::deque<Waiting> waiting_;
  std::optional<Waiting> paused_;
};

}  // namespace revenant
