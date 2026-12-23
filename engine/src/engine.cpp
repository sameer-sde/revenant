#include "engine.h"

#include <algorithm>
#include <stdexcept>

namespace mx = mlx::core;

namespace revenant {

Engine::Engine(const Model& model, int min_rows, int max_rows)
    : model_(model), min_rows_(min_rows), max_rows_(max_rows) {
  if (min_rows < 1 || max_rows < min_rows) {
    throw std::invalid_argument("need 1 <= min_rows <= max_rows");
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
  resume({std::move(request), {}, {}});
}

void Engine::resume(Saved saved) {
  if (saved.request.prompt.empty() || saved.request.max_tokens < 1) {
    throw std::invalid_argument("a request needs a prompt and a positive max_tokens");
  }
  waiting_.push_back(std::move(saved));
}

Saved Engine::save(int id) const {
  for (int i = 0; i < rows(); i++) {
    const auto& row = rows_[i];
    if (!row || row->request.id != id) {
      continue;
    }
    Saved saved{row->request, row->delivered, {}};
    // In the middle of a replay the cache is behind, so leave it out.
    if (row->fed + 1 == row->delivered.size()) {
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
  for (const auto& saved : waiting_) {
    if (saved.request.id == id) {
      return saved;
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

Output Engine::deliver(Row& row, int token, mx::array scores) const {
  row.delivered.push_back(token);
  const auto& stop = row.request.stop;
  const bool done = static_cast<int>(row.delivered.size()) >= row.request.max_tokens ||
      std::find(stop.begin(), stop.end(), token) != stop.end();
  return {row.request.id, token, done, std::move(scores)};
}

void Engine::admit(Saved saved, std::vector<Output>& out) {
  const int at = find_row();
  Row row{std::move(saved.request), std::move(saved.delivered), 0};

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
      const auto [k, v] = cache[i].contents();
      cache_[i].place(at, k, v);
      cache_[i].collect(work);
    }
    mx::eval(work);
    if (row.delivered.empty()) {
      out.push_back(deliver(row, mx::argmax(scores).item<uint32_t>(), scores));
      if (out.back().done) {
        for (auto& layer : cache_) {
          layer.clear(at);
        }
        return;
      }
    }
  }
  rows_[at] = std::move(row);
}

std::vector<Output> Engine::step() {
  std::vector<Output> out;
  if (!waiting_.empty() && running() < max_rows_) {
    Saved next = std::move(waiting_.front());
    waiting_.pop_front();
    admit(std::move(next), out);
  }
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
      row.reset();
    }
    for (auto& layer : cache_) {
      layer.clear(i);
    }
  }
  return out;
}

}  // namespace revenant
