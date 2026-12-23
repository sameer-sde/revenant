#include "engine.h"

#include <algorithm>
#include <stdexcept>

namespace mx = mlx::core;

namespace revenant {

Engine::Engine(const Model& model, int min_rows, int max_rows, int pause_after)
    : model_(model), min_rows_(min_rows), max_rows_(max_rows), pause_after_(pause_after) {
  if (min_rows < 1 || max_rows < min_rows || pause_after < 1) {
    throw std::invalid_argument("need 1 <= min_rows <= max_rows and 1 <= pause_after");
  }
  start(min_rows);
}

void Engine::start(int rows) {
  rows_.assign(rows, std::nullopt);
  cache_ = model_.new_slots(rows);
}

int Engine::running() const {
  return std::count_if(rows_.begin(), rows_.end(), [](const auto& r) { return r.has_value(); });
}

void Engine::submit(Request request) {
  resume({std::move(request), {}, {}, {}});
}

void Engine::resume(Saved saved) {
  if (saved.request.prompt.empty() || saved.request.max_tokens < 1) {
    throw std::invalid_argument("a request needs a prompt and a positive max_tokens");
  }
  // The last delivered token was never fed back, so no cache can hold it.
  if (saved.block && saved.block->shape(0) >= static_cast<int>(saved.delivered.size())) {
    throw std::invalid_argument("the block holds more tokens than were delivered");
  }
  waiting_.push_back({std::move(saved), arrivals_++, steps_});
}

std::optional<int> Engine::paused() const {
  return paused_ ? std::optional(paused_->saved.request.id) : std::nullopt;
}

Saved Engine::save_row(int i) const {
  const Row& row = *rows_[i];
  Saved saved{row.request, row.delivered, {}, {}};
  // In the middle of a replay the cache is behind, so leave it out.
  if (row.fed + 1 == row.delivered.size()) {
    std::vector<mx::array> work;
    for (const auto& layer : cache_) {
      const auto [k, v] = layer.extract(i);
      // Copies, so the request does not depend on this engine's memory.
      saved.cache.emplace_back(mx::copy(mx::contiguous(k)), mx::copy(mx::contiguous(v)));
      work.push_back(saved.cache.back().first);
      work.push_back(saved.cache.back().second);
    }
    mx::eval(work);
  }
  return saved;
}

Saved Engine::save(int id) const {
  for (int i = 0; i < rows(); i++) {
    if (rows_[i] && rows_[i]->request.id == id) {
      return save_row(i);
    }
  }
  if (paused() == id) {
    return paused_->saved;
  }
  for (const auto& w : waiting_) {
    if (w.saved.request.id == id) {
      return w.saved;
    }
  }
  throw std::out_of_range("no request with this id");
}

// A free row, adding one if allowed. -1 if there is none.
int Engine::find_row() {
  if (running() == 0 && rows() > min_rows_) {
    start(min_rows_);  // nobody is here, so going back to the small size is free
  }
  for (int i = 0; i < rows(); i++) {
    if (!rows_[i]) {
      return i;
    }
  }
  if (rows() == max_rows_) {
    return -1;
  }
  rows_.emplace_back();
  for (auto& layer : cache_) {
    layer.add_rows(1);
  }
  return rows() - 1;
}

void Engine::free_row(int i) {
  rows_[i].reset();
  for (auto& layer : cache_) {
    layer.clear(i);
  }
}

bool Engine::cancel(int id) {
  for (int i = 0; i < rows(); i++) {
    if (rows_[i] && rows_[i]->request.id == id) {
      free_row(i);
      return true;
    }
  }
  if (paused() == id) {
    paused_.reset();
    return true;
  }
  return std::erase_if(waiting_, [&](const Waiting& w) { return w.saved.request.id == id; }) > 0;
}

// The request to pause, or -1 if everyone is safe. It is the newest one, except:
//  - the oldest is never paused, so someone always gets to finish
//  - nobody is paused twice
//  - a request that waited until someone was paused for it keeps its row
//  - a request in the middle of a replay would have to start the replay again
int Engine::find_victim() const {
  int victim = -1, oldest = -1;
  for (int i = 0; i < rows(); i++) {
    const auto& row = rows_[i];
    if (!row) {
      continue;
    }
    if (oldest < 0 || row->arrival < rows_[oldest]->arrival) {
      oldest = i;
    }
    if (row->can_be_paused && row->fed + 1 == row->delivered.size() &&
        (victim < 0 || row->arrival > rows_[victim]->arrival)) {
      victim = i;
    }
  }
  return victim == oldest ? -1 : victim;
}

void Engine::let_someone_in(std::vector<Output>& out) {
  if (!paused_ && waiting_.empty()) {
    return;
  }
  int at = find_row();
  if (at >= 0) {
    Waiting next = std::move(paused_ ? *paused_ : waiting_.front());
    paused_ ? paused_.reset() : waiting_.pop_front();
    admit(std::move(next), at, out);
    return;
  }
  if (paused_ || steps_ - waiting_.front().since < pause_after_ || (at = find_victim()) < 0) {
    return;
  }
  paused_ = Waiting{save_row(at), rows_[at]->arrival, steps_, false, rows_[at]->copied};
  free_row(at);
  Waiting next = std::move(waiting_.front());
  waiting_.pop_front();
  next.can_be_paused = false;
  admit(std::move(next), at, out);
}

Output Engine::deliver(Row& row, int token, mx::array scores) const {
  row.delivered.push_back(token);
  const auto& stop = row.request.stop;
  const bool done = static_cast<int>(row.delivered.size()) >= row.request.max_tokens ||
      std::find(stop.begin(), stop.end(), token) != stop.end();
  return {row.request.id, token, done, std::move(scores)};
}

void Engine::admit(Waiting next, int at, std::vector<Output>& out) {
  Saved& saved = next.saved;
  Row row{std::move(saved.request), std::move(saved.delivered), 0, next.arrival, next.can_be_paused, next.copied};

  if (!saved.cache.empty()) {
    for (size_t i = 0; i < cache_.size(); i++) {
      cache_[i].place(at, saved.cache[i].first, saved.cache[i].second);
    }
    row.fed = row.delivered.size() - 1;
  } else {
    // Read the prompt alone, in one pass.
    auto cache = model_.new_cache();
    const int n = row.request.prompt.size();
    const auto all = model_.forward(mx::array(row.request.prompt.data(), {1, n}, mx::int32), cache);
    const auto scores = mx::astype(mx::reshape(mx::slice(all, {0, n - 1, 0}, {1, n, all.shape(2)}), {-1}), mx::float32);
    std::vector<mx::array> work = {scores};
    for (size_t i = 0; i < cache_.size(); i++) {
      auto [k, v] = cache[i].contents();
      if (saved.block) {
        // [n, 2 * layers, heads, size] to [2 * layers, heads, n, size], then this layer's part.
        const auto all = mx::transpose(*saved.block, {1, 2, 0, 3});
        const int l = i;
        const mx::Shape end = {0, all.shape(1), all.shape(2), all.shape(3)};
        auto part = [&](int j) { return mx::slice(all, {j, 0, 0, 0}, {j + 1, end[1], end[2], end[3]}); };
        k = mx::concatenate({k, part(2 * l)}, 2);
        v = mx::concatenate({v, part(2 * l + 1)}, 2);
      }
      cache_[i].place(at, k, v);
      cache_[i].collect(work);
    }
    mx::eval(work);
    row.fed = saved.block ? saved.block->shape(0) : 0;
    if (row.delivered.empty()) {
      out.push_back(deliver(row, mx::argmax(scores).item<uint32_t>(), scores));
      if (out.back().done) {
        free_row(at);
        return;
      }
    }
  }
  rows_[at] = std::move(row);
}

std::vector<Output> Engine::step() {
  std::vector<Output> out;
  steps_++;
  let_someone_in(out);
  if (running() == 0) {
    return out;
  }

  std::vector<int> tokens(rows(), 0);  // spare rows get a token nobody reads
  for (int i = 0; i < rows(); i++) {
    if (rows_[i]) {
      tokens[i] = rows_[i]->delivered.at(rows_[i]->fed);
    }
  }
  const auto logits = model_.forward(mx::array(tokens.data(), {rows(), 1}, mx::int32), cache_);
  const auto scores = mx::astype(mx::reshape(logits, {rows(), -1}), mx::float32);
  const auto best = mx::argmax(scores, 1, false);
  std::vector<mx::array> work = {scores, best};
  for (const auto& layer : cache_) {
    layer.collect(work);
  }
  mx::eval(work);

  for (int i = 0; i < rows(); i++) {
    auto& row = rows_[i];
    if (row) {
      row->fed++;
      if (row->fed < row->delivered.size()) {
        continue;  // replaying: the user already has the next token
      }
      out.push_back(deliver(*row, best.data<uint32_t>()[i], mx::take(scores, i, 0)));
      if (!out.back().done) {
        continue;
      }
    }
    free_row(i);
  }
  return out;
}

std::vector<Copy> Engine::copy_new(int every) {
  constexpr size_t kMost = 256;  // so that catching up after a move does not stop everyone
  std::vector<Copy> copies;
  std::vector<mx::array> work;
  for (int i = 0; i < rows(); i++) {
    auto& row = rows_[i];
    if (!row || row->fed < row->copied + every) {
      continue;
    }
    const int n = std::min(row->fed - row->copied, kMost);
    const int start = row->request.prompt.size() + row->copied;
    std::vector<mx::array> parts;
    for (const auto& layer : cache_) {
      const auto [k, v] = layer.range(i, start, start + n);
      parts.push_back(k);
      parts.push_back(v);
    }
    const auto block = mx::contiguous(mx::transpose(mx::concatenate(parts, 0), {2, 0, 1, 3}));
    const auto first = row->delivered.begin() + row->copied;
    copies.push_back({row->request.id, static_cast<int>(row->copied), {first, first + n}, block});
    work.push_back(block);
    row->copied += n;
  }
  mx::eval(work);  // now, or the next step would have to keep the old cache alive
  return copies;
}

}  // namespace revenant
