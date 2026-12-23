#pragma once
#include <deque>
#include <optional>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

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
// sent to the user but not fed back yet. An empty cache is fine too: the
// delivered tokens are then replayed one at a time.
struct Saved {
  Request request;
  std::vector<int> delivered;
  std::vector<std::pair<mlx::core::array, mlx::core::array>> cache;  // one per layer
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
//  - When all rows are taken, requests wait, first come, first served.
class Engine {
 public:
  explicit Engine(const Model& model, int min_rows = 6, int max_rows = 15);

  void submit(Request request);
  void resume(Saved saved);
  Saved save(int id) const;  // the request keeps running here

  // Let in at most one waiting request, then give every running one a step.
  std::vector<Output> step();

  int rows() const { return static_cast<int>(rows_.size()); }
  int running() const;
  int waiting() const { return static_cast<int>(waiting_.size()); }
  bool idle() const { return running() == 0 && waiting_.empty(); }

 private:
  struct Row {
    Request request;
    std::vector<int> delivered;
    size_t fed;  // how many delivered tokens the cache already holds
  };

  void start(int rows);
  int find_row();
  void admit(Saved saved, std::vector<Output>& out);
  Output deliver(Row& row, int token, mlx::core::array scores) const;

  const Model& model_;
  const int min_rows_, max_rows_;
  std::vector<std::optional<Row>> rows_;
  std::vector<SlotCache> cache_;  // one per layer
  std::deque<Saved> waiting_;
};

}  // namespace revenant
