#include "engine.h"

#include <algorithm>
#include <stdexcept>

namespace mx = mlx::core;

namespace revenant {

Engine::Engine(const Model& model, int min_rows, int max_rows, int pause_after, size_t memory_limit)
    : model_(model),
      min_rows_(min_rows),
      max_rows_(max_rows),
      pause_after_(pause_after),
      rule_(model.memory_rule(memory_limit, min_rows)) {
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
  const auto why = rule_.too_long(saved.request.prompt.size(), saved.request.max_tokens);
  if (!why.empty()) {
    throw std::invalid_argument(why);
  }
  // An answer that was cut off waits behind the others that were, but before new ones.
  auto at = waiting_.end();
  if (!saved.delivered.empty()) {
    at = std::find_if(waiting_.begin(), waiting_.end(), [](const Waiting& w) { return w.saved.delivered.empty(); });
  }
  waiting_.insert(at, {std::move(saved), arrivals_++, steps_});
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

// Nobody is here, so going back to the small size is free.
void Engine::shrink_if_empty() {
  if (running() == 0 && (rows() > min_rows_ || cache_[0].capacity() > MemoryRule::kGrow)) {
    start(min_rows_);
  }
}

// The longest any row will ever be, once `next` is in and row `leaving` is out.
int Engine::final_length(const Waiting& next, int leaving) const {
  int longest = next.saved.request.prompt.size() + next.saved.request.max_tokens;
  for (int i = 0; i < rows(); i++) {
    if (rows_[i] && i != leaving) {
      longest = std::max<int>(longest, rows_[i]->request.prompt.size() + rows_[i]->request.max_tokens);
    }
  }
  return longest;
}

// Memory outside the batch: the prompt that has to be read, and paused requests.
size_t Engine::extra_bytes(const Waiting& next, int leaving) const {
  auto held = [&](const Request& r, size_t delivered) { return (r.prompt.size() + delivered) * rule_.bytes_per_token; };
  size_t bytes = next.saved.cache.empty() ? rule_.reading(next.saved.request.prompt.size()) : 0;
  if (paused_) {
    bytes += held(paused_->saved.request, paused_->saved.delivered.size());
  }
  if (leaving >= 0) {
    bytes += held(rows_[leaving]->request, rows_[leaving]->delivered.size());
  }
  return bytes;
}

// Is there memory for everyone's full answer, if `next` gets in now? `leaving` is a
// row that would be paused for it.
bool Engine::fits(const Waiting& next, int leaving) const {
  const int count = running() + (leaving < 0 ? 1 : 0);
  return rule_.limit == 0 ||
      rule_.cache(count, final_length(next, leaving)) + extra_bytes(next, leaving) <= rule_.limit;
}

// Squeeze out the spare rows and the unused length. Moving to another row does not
// change an answer, because every request starts at position 0 of its row.
void Engine::compact(int rows) {
  std::vector<int> keep;
  std::vector<std::optional<Row>> kept;
  for (int i = 0; i < this->rows(); i++) {
    if (rows_[i]) {
      keep.push_back(i);
      kept.push_back(std::move(rows_[i]));
    }
  }
  kept.resize(rows);
  rows_ = std::move(kept);
  for (auto& layer : cache_) {
    layer.compact(keep, rows);
    std::vector<mx::array> work;
    layer.collect(work);
    mx::eval(work);  // one layer at a time, as in grow
  }
}

// Make the batch at least this big. One layer at a time, because the old and the new
// block of a layer exist together until it is copied.
void Engine::grow(int rows, int length) {
  for (auto& layer : cache_) {
    if (layer.reserve(rows, length)) {
      std::vector<mx::array> work;
      layer.collect(work);
      mx::eval(work);
    }
  }
}

// A free row for `next`, or -1 if it has to wait for a row or for memory.
int Engine::find_row(const Waiting& next) {
  if (running() == max_rows_ || !fits(next)) {
    return -1;
  }
  shrink_if_empty();
  const bool full = running() == rows();
  if (rule_.limit) {
    // It fits if the batch is as small as it can be. Is that needed?
    const int longest = std::max(cache_[0].capacity(), final_length(next, -1));
    if (rule_.cache(rows() + full, longest) + extra_bytes(next, -1) > rule_.limit) {
      compact(std::max(min_rows_, running() + 1));
    }
  }
  for (int i = 0; i < rows(); i++) {
    if (!rows_[i]) {
      return i;
    }
  }
  rows_.emplace_back();
  grow(rows(), 0);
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

bool Engine::let_someone_in(std::vector<Output>& out) {
  if (!paused_ && waiting_.empty()) {
    return false;
  }
  int at = find_row(paused_ ? *paused_ : waiting_.front());
  if (at >= 0) {
    Waiting next = std::move(paused_ ? *paused_ : waiting_.front());
    paused_ ? paused_.reset() : waiting_.pop_front();
    admit(std::move(next), at, out);
    return true;
  }
  // Pausing helps against a shortage of rows. For memory, everyone just waits.
  if (paused_ || running() < max_rows_ || steps_ - waiting_.front().since < pause_after_ ||
      (at = find_victim()) < 0 || !fits(waiting_.front(), at)) {
    return false;
  }
  paused_ = Waiting{save_row(at), rows_[at]->arrival, steps_, false, rows_[at]->copied};
  free_row(at);
  Waiting next = std::move(waiting_.front());
  waiting_.pop_front();
  next.can_be_paused = false;
  at = find_row(next);  // it fits, but the batch may have to be made smaller first
  admit(std::move(next), at, out);
  return true;
}

Output Engine::deliver(Row& row, int token, mx::array scores) const {
  row.delivered.push_back(token);
  const auto& stop = row.request.stop;
  const bool done = static_cast<int>(row.delivered.size()) >= row.request.max_tokens ||
      std::find(stop.begin(), stop.end(), token) != stop.end();
  return {row.request.id, token, done, std::move(scores)};
}

// Returns the scores behind the first new token, and fills the cache. All of it is
// computed here, so its working memory is free again before the batch grows.
mx::array Engine::read_prompt(const std::vector<int>& prompt, std::vector<KVCache>& cache) const {
  const int n = prompt.size();
  const auto all = model_.forward(mx::array(prompt.data(), {1, n}, mx::int32), cache);
  const int m = all.shape(1);
  const auto scores = mx::astype(mx::reshape(mx::slice(all, {0, m - 1, 0}, {1, m, all.shape(2)}), {-1}), mx::float32);
  std::vector<mx::array> work = {scores};
  for (const auto& layer : cache) {
    layer.collect(work);
  }
  mx::eval(work);
  return scores;
}

void Engine::admit(Waiting next, int at, std::vector<Output>& out) {
  Saved& saved = next.saved;
  Row row{std::move(saved.request), std::move(saved.delivered), 0, next.arrival, next.can_be_paused, next.copied};

  if (!saved.cache.empty()) {
    grow(rows(), saved.cache[0].first.shape(2));
    for (size_t i = 0; i < cache_.size(); i++) {
      cache_[i].place(at, saved.cache[i].first, saved.cache[i].second);
    }
    row.fed = row.delivered.size() - 1;
  } else {
    // Read the prompt alone, in one pass.
    auto cache = model_.new_cache();
    const int n = row.request.prompt.size();
    const auto scores = read_prompt(row.request.prompt, cache);
    grow(rows(), n + (saved.block ? saved.block->shape(0) : 0));
    std::vector<mx::array> work;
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
  // Prompts are read alone, one after another, and each first token goes out at once.
  // After a few of them the running answers get their turn, so nobody freezes for long.
  const int next = paused_ || waiting_.empty() ? 0 : waiting_.front().saved.request.prompt.size();
  if (reads_ == 0 || (reads_ < kReadsInARow && read_tokens_ + next <= kReadTokensInARow)) {
    if (let_someone_in(out)) {
      reads_++;
      read_tokens_ += next;
      shrink_if_empty();
      return out;
    }
  }
  reads_ = read_tokens_ = 0;
  if (running() == 0) {
    shrink_if_empty();
    return out;
  }

  std::vector<int> tokens(rows(), 0);  // spare rows get a token nobody reads
  for (int i = 0; i < rows(); i++) {
    if (rows_[i]) {
      tokens[i] = rows_[i]->delivered.at(rows_[i]->fed);
    }
  }
  grow(rows(), cache_[0].longest() + 1);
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
  shrink_if_empty();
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
