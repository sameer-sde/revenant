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
//  - If the first in line has waited `pause_after` steps, the newest running
//    request is paused to let it in. See find_victim for who is safe.
//  - A paused request keeps its full cache and gets the next free row, ahead of
//    everyone. Only one request is paused at a time, so that memory is bounded.
//
// Waiting is counted in steps, not seconds, so a run can be repeated exactly.
class Engine {
 public:
  explicit Engine(const Model& model, int min_rows = 6, int max_rows = 15, int pause_after = 200);

  void submit(Request request);
  void resume(Saved saved);
  Saved save(int id) const;  // the request keeps running here

  // Forget a request, wherever it is. Returns false if it is not here.
  bool cancel(int id);

  // Let in at most one request, then give every running one a step.
  std::vector<Output> step();

  int rows() const { return static_cast<int>(rows_.size()); }
  int running() const;
  int waiting() const { return static_cast<int>(waiting_.size()); }
  std::optional<int> paused() const;  // id of the paused request
  bool idle() const { return running() == 0 && waiting_.empty() && !paused_; }

 private:
  struct Row {
    Request request;
    std::vector<int> delivered;
    size_t fed;         // how many delivered tokens the cache already holds
    long arrival;       // smaller came earlier
    bool can_be_paused;
  };
  struct Waiting {
    Saved saved;
    long arrival;
    long since;  // the step it started waiting
    bool can_be_paused = true;
  };

  void start(int rows);
  int find_row();
  void free_row(int i);
  int find_victim() const;
  Saved save_row(int i) const;
  void let_someone_in(std::vector<Output>& out);
  void admit(Waiting next, int at, std::vector<Output>& out);
  Output deliver(Row& row, int token, mlx::core::array scores) const;

  const Model& model_;
  const int min_rows_, max_rows_, pause_after_;
  long steps_ = 0, arrivals_ = 0;
  std::vector<std::optional<Row>> rows_;
  std::vector<SlotCache> cache_;  // one per layer
  std::deque<Waiting> waiting_;
  std::optional<Waiting> paused_;
};

}  // namespace revenant
