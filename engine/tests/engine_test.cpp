// Tests for the scheduler, on a tiny model.   engine_test MODEL_DIR
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <random>
#include <stdexcept>
#include <string>

#include "engine.h"

namespace mx = mlx::core;
using namespace revenant;

static void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

static Request request(int id, int max_tokens = 10) {
  std::vector<int> prompt;
  for (int i = 0; i < 3 + id % 7; i++) prompt.push_back((7 * id + 3 * i) % 200);
  return {id, prompt, max_tokens, {}};
}

static std::map<int, std::vector<int>> run(Engine& engine) {
  std::map<int, std::vector<int>> answers;
  while (!engine.idle()) {
    for (const auto& o : engine.step()) answers[o.id].push_back(o.token);
  }
  return answers;
}

static void everyone_is_served(const Model& model) {
  Engine engine(model);
  for (int id = 0; id < 40; id++) engine.submit(request(id, 1 + id % 9));
  const auto answers = run(engine);
  check(answers.size() == 40, "all 40 requests should finish");
  for (int id = 0; id < 40; id++) check(static_cast<int>(answers.at(id).size()) == 1 + id % 9, "every answer should have its own length");
}

static void rows_stay_in_the_size_group(const Model& model) {
  Engine engine(model);
  check(engine.rows() == 6, "an empty engine should have 6 rows");
  for (int id = 0; id < 20; id++) engine.submit(request(id, 40));
  int most = 0;
  while (!engine.idle()) {
    engine.step();
    check(engine.rows() >= 6 && engine.rows() <= 15, "rows should stay from 6 to 15");
    check(engine.running() <= 15, "at most 15 requests should run");
    most = std::max(most, engine.rows());
  }
  check(most == 15, "20 requests should fill all 15 rows");
  engine.submit(request(99, 3));
  engine.step();
  check(engine.rows() == 6, "after everyone left, the next request should start at 6 rows");
}

static void first_come_first_served(const Model& model) {
  Engine engine(model, 6, 6);
  for (int id = 0; id < 12; id++) engine.submit(request(id, 5));
  std::vector<int> order;
  std::map<int, int> seen;
  while (!engine.idle()) {
    for (const auto& o : engine.step()) {
      if (seen[o.id]++ == 0) order.push_back(o.id);
    }
  }
  for (int id = 0; id < 12; id++) check(order.at(id) == id, "requests should start in the order they came");
}

static void answers_do_not_depend_on_the_others(const Model& model) {
  Engine alone(model), busy(model);
  alone.submit(request(3, 30));
  for (int id = 0; id < 25; id++) busy.submit(request(id, id == 3 ? 30 : 4 + id));
  check(run(alone).at(3) == run(busy).at(3), "request 3 should get the same answer alone and in a crowd");
}

static void stops_at_a_stop_token(const Model& model) {
  Engine a(model), b(model);
  auto r = request(1, 20);
  a.submit(r);
  const auto full = run(a).at(1);
  r.stop = {full[7]};
  b.submit(r);
  const auto cut = run(b).at(1);
  check(cut.back() == full[7] && cut.size() <= 8, "the answer should end with the stop token");
}

static void recovery(const Model& model, bool with_cache) {
  Engine reference(model), first(model), second(model);
  reference.submit(request(5, 30));
  const auto want = run(reference).at(5);
  check(std::set<int>(want.begin(), want.end()).size() > 5, "the test model should give varied answers");
  for (int id = 4; id < 8; id++) first.submit(request(id, 30));
  while (first.waiting()) first.step();
  for (int i = 0; i < 6; i++) first.step();
  auto saved = first.save(5);
  check(saved.delivered.size() > 5 && saved.delivered.size() < 30, "the crash should be in the middle of the answer");
  if (!with_cache) saved.cache.clear();
  auto got = saved.delivered;
  for (int id = 20; id < 28; id++) second.submit(request(id, 12));
  second.resume(saved);
  const auto rest = run(second).at(5);
  got.insert(got.end(), rest.begin(), rest.end());
  check(got == want, "no token should be lost, repeated or changed");
}

static void pausing_is_fair_and_exact(const Model& model) {
  std::map<int, std::vector<int>> want;
  for (int id = 0; id < 24; id++) {
    Engine alone(model);
    alone.submit(request(id, 20 + 5 * (id % 4)));
    want[id] = run(alone).at(id);
  }
  Engine engine(model, 6, 6, 5);
  for (int id = 0; id < 24; id++) engine.submit(request(id, 20 + 5 * (id % 4)));
  std::map<int, std::vector<int>> got;
  std::map<int, int> pauses;
  std::optional<int> before;
  std::set<int> let_in_by_a_pause;
  while (!engine.idle()) {
    const auto out = engine.step();
    const auto now = engine.paused();
    for (const auto& o : out) {
      const bool is_new = got[o.id].empty();
      check(!(is_new && before && now == before), "nobody new should get in while someone is paused");
      if (is_new && now && now != before) let_in_by_a_pause.insert(o.id);
      got[o.id].push_back(o.token);
    }
    if (now && now != before) pauses[*now]++;
    before = now;
  }
  check(pauses.size() >= 2, "this load should cause some pauses");
  check(!pauses.count(0), "the oldest request should never be paused");
  for (const auto& [id, n] : pauses) {
    check(n == 1, "nobody should be paused twice");
    check(!let_in_by_a_pause.count(id), "a request let in by a pause should keep its row");
  }
  check(got == want, "pausing should not lose, repeat or change a token");
}

static void nobody_is_paused_early(const Model& model) {
  Engine engine(model, 6, 6, 1000);
  for (int id = 0; id < 12; id++) engine.submit(request(id, 20));
  while (!engine.idle()) {
    engine.step();
    check(!engine.paused(), "nobody has waited long enough");
  }
}

static void a_paused_request_can_be_saved(const Model& model) {
  Engine alone(model), engine(model, 6, 6, 3), other(model);
  alone.submit(request(5, 30));
  const auto want = run(alone).at(5);
  for (int id = 0; id < 7; id++) engine.submit(request(id, 30));
  while (!engine.paused()) engine.step();
  check(engine.paused() == 5, "the newest running request should be paused");
  const auto saved = engine.save(5);
  check(!saved.cache.empty(), "a paused request should keep its cache");
  other.resume(saved);
  auto got = saved.delivered;
  const auto rest = run(other).at(5);
  got.insert(got.end(), rest.begin(), rest.end());
  check(got == want, "it should continue exactly in another engine");
}

static void cancelling_leaves_the_others_alone(const Model& model) {
  Engine engine(model, 6, 6, 3);
  for (int id = 0; id < 9; id++) engine.submit(request(id, 30));
  std::map<int, std::vector<int>> got;
  auto step = [&] {
    for (const auto& o : engine.step()) got[o.id].push_back(o.token);
  };
  while (!engine.paused()) step();
  const int paused = *engine.paused();
  check(engine.cancel(2), "a running request can be cancelled");
  check(engine.cancel(paused), "a paused request can be cancelled");
  check(engine.cancel(8), "a waiting request can be cancelled");
  check(!engine.cancel(8) && !engine.cancel(77), "an unknown request cannot be cancelled");
  while (!engine.idle()) step();
  for (int id = 0; id < 8; id++) {
    if (id == 2 || id == paused) continue;
    Engine alone(model);
    alone.submit(request(id, 30));
    check(run(alone).at(id) == got.at(id), "everyone else should get their full, exact answer");
  }
  check(got[2].size() < 30 && got.count(8) == 0, "cancelled requests should stop");
}

// Copies made while the request runs, joined, and cut to what is usable.
static void continue_from_copies(const Model& model) {
  Engine alone(model), first(model);
  alone.submit(request(5, 90));
  const auto want = run(alone).at(5);
  for (int id = 3; id < 8; id++) first.submit(request(id, 90));
  std::vector<int> delivered;
  std::vector<mx::array> blocks;
  size_t copied = 0;
  while (delivered.size() < 75) {
    for (const auto& o : first.step()) {
      if (o.id == 5) delivered.push_back(o.token);
    }
    for (const auto& c : first.copy_new(16)) {
      if (c.id != 5) continue;
      check(c.from == static_cast<int>(copied), "every entry should be copied once, in order");
      check(std::equal(c.tokens.begin(), c.tokens.end(), delivered.begin() + copied), "a copy should name its tokens");
      copied += c.tokens.size();
      blocks.push_back(c.block);
    }
  }
  check(copied == 64, "four copies of 16 should have been made");
  const auto all = mx::concatenate(blocks, 0);
  for (const int n : {1, 16, 40, 64}) {  // 40 cuts through the middle of a copy
    Engine second(model);
    for (int id = 20; id < 27; id++) second.submit(request(id, 12));
    Saved saved{request(5, 90), delivered, {}, mx::slice(all, {0, 0, 0, 0}, {n, all.shape(1), all.shape(2), all.shape(3)})};
    second.resume(saved);
    auto got = delivered;
    const auto rest = run(second).at(5);
    got.insert(got.end(), rest.begin(), rest.end());
    check(got == want, "the answer should be exact from " + std::to_string(n) + " copied tokens");
  }
  Engine third(model);
  Saved bad{request(5, 90), {delivered.begin(), delivered.begin() + 64}, {}, all};
  try {
    third.resume(bad);
  } catch (const std::invalid_argument&) {
    return;
  }
  check(false, "a block that holds the last delivered token should be refused");
}

// Short requests, with a long one now and then.
static Request mixed(int id) {
  auto r = request(id, 10 + 7 * (id % 9));
  if (id % 8 == 5) r.prompt.resize(300 + 40 * (id % 5), 7);
  return r;
}

// A batch of this size, plus the reading of a prompt.
static size_t bytes(const Model& model, int rows, int length, int prompt) {
  const auto rule = model.memory_rule(0, 6);
  return rule.cache(rows, length) + rule.reading(prompt);
}

static void new_users_do_not_freeze_the_others(const Model& model) {
  Engine engine(model);
  engine.submit(request(0, 60));
  while (!engine.running()) engine.step();
  engine.step();
  for (int id = 1; id < 11; id++) engine.submit(request(id, 30));
  Request big = request(11, 30);
  big.prompt.resize(600, 7);
  engine.submit(big);
  engine.submit(request(12, 30));
  int quiet = 0, reads = 0, most = 0;
  bool big_alone = true;
  while (engine.waiting()) {
    const auto out = engine.step();
    const bool everyone = std::any_of(out.begin(), out.end(), [](const auto& o) { return o.id == 0; });
    if (everyone) {
      quiet = 0;
      continue;
    }
    check(out.size() == 1, "a first token should go out as soon as its prompt is read");
    if (out[0].id == 11) big_alone = quiet == 0;
    if (out[0].id == 12) big_alone = big_alone && quiet == 0;
    reads++;
    most = std::max(most, ++quiet);
  }
  check(reads == 12 && most == 4, "four short prompts should be read in a row, and no more");
  check(big_alone, "a long prompt should not be read right after or before another one");
}

static void memory_stays_under_the_limit(const Model& model) {
  std::map<int, std::vector<int>> want;
  for (int id = 0; id < 60; id++) {
    Engine alone(model);
    alone.submit(mixed(id));
    want[id] = run(alone).at(id);
  }
  const size_t limit = bytes(model, 8, 512, 460);
  for (const bool pausing : {false, true}) {
    const int max_rows = pausing ? 7 : 15;
    Engine engine(model, 6, max_rows, pausing ? 3 : 200, limit);
    std::map<int, std::vector<int>> got;
    std::mt19937 random(1);
    int next = 0, most = 0, pauses = 0;
    bool waited = false, shrank = false;
    while (next < 60 || !engine.idle()) {
      for (int n = random() % 3; n > 0 && next < 60; n--) engine.submit(mixed(next++));
      const int rows = engine.rows();
      for (const auto& o : engine.step()) got[o.id].push_back(o.token);
      check(engine.cache_bytes() <= limit, "the cache should stay under the limit");
      waited = waited || (engine.waiting() && engine.running() < max_rows);
      shrank = shrank || (engine.running() && engine.rows() < rows);
      most = std::max(most, engine.running());
      pauses += engine.paused().has_value();
    }
    check(got == want, "waiting for memory should not change a token");
    check(waited, "this load should make requests wait for memory");
    check(pausing ? pauses > 0 : shrank && most > 8, "this load should cause pauses, or make the batch shrink");
  }
}

// A bigger batch is a new block of memory. Old and new must not both exist in full, or
// the peak would be twice the cache.
static void growing_needs_little_extra(const Model& model) {
  Engine engine(model);
  Request big = request(1, 200);
  big.prompt.resize(2000, 9);
  engine.submit(big);
  for (int id = 2; id < 7; id++) engine.submit(request(id, 200));
  while (engine.running() < 6) engine.step();
  auto extra = [&](auto action) {
    const size_t before = mx::get_active_memory(), cache = engine.cache_bytes();
    mx::reset_peak_memory();
    action();
    check(engine.cache_bytes() > cache, "the cache should have grown");
    return (mx::get_peak_memory() - before - (engine.cache_bytes() - cache)) / double(cache);
  };
  const double row = extra([&] { engine.submit(request(7, 5)); engine.step(); });
  const double longer = extra([&] { while (engine.cache_bytes() == size_t(7) * 2048 * model.block_bytes(1)) engine.step(); });
  check(row < 0.7 && longer < 0.7, "growing took " + std::to_string(row) + " and " + std::to_string(longer) +
                                       " of the cache on top");
}

static void nobody_overtakes_a_long_request(const Model& model) {
  // Room for the long one and 7 others.
  Engine engine(model, 6, 15, 5, bytes(model, 8, 1024, 600));
  for (int id = 0; id < 14; id++) engine.submit(request(id, 40 + 5 * id));
  while (engine.running() < 14) engine.step();
  Request big = request(50, 300);
  big.prompt.resize(600, 9);
  engine.submit(big);
  for (int id = 60; id < 70; id++) engine.submit(request(id, 5));
  std::vector<int> order;
  std::set<int> seen;
  int with = 0;
  while (!engine.idle()) {
    for (const auto& o : engine.step()) {
      if (o.id >= 50 && seen.insert(o.id).second) order.push_back(o.id);
      if (o.id == 50 && !with) with = engine.running();
    }
    check(!engine.paused(), "nobody should be paused to make room in memory");
  }
  check(order.size() == 11 && order[0] == 50, "short requests that came later should not get in first");
  check(with >= 7, "it should not wait until everyone has finished");
}

static void cut_off_answers_go_first(const Model& model) {
  // Two answers that another engine had started.
  std::map<int, std::vector<int>> want, got;
  std::vector<Saved> cut_off;
  for (const int id : {30, 31}) {
    Engine other(model);
    other.submit(request(id, 40));
    for (int i = 0; i < 10; i++) {
      for (const auto& o : other.step()) want[id].push_back(o.token);
    }
    auto saved = other.save(id);
    saved.cache.clear();
    got[id] = saved.delivered;
    cut_off.push_back(saved);
    const auto rest = run(other).at(id);  // a copy: the map is gone after this line
    want[id].insert(want[id].end(), rest.begin(), rest.end());
  }
  // Room for the long one and 7 others, and it is already waiting.
  Engine engine(model, 6, 15, 200, bytes(model, 8, 1024, 600));
  for (int id = 0; id < 14; id++) engine.submit(request(id, 40 + 5 * id));
  while (engine.running() < 14) engine.step();
  Request big = request(50, 300);
  big.prompt.resize(600, 9);
  engine.submit(big);
  engine.submit(request(60, 5));
  engine.step();
  check(engine.waiting() == 2, "the long one should have to wait");
  for (auto& saved : cut_off) engine.resume(std::move(saved));
  std::vector<int> order;
  std::set<int> seen;
  while (!engine.idle()) {
    for (const auto& o : engine.step()) {
      if (o.id >= 30 && seen.insert(o.id).second) order.push_back(o.id);
      if (want.count(o.id)) got[o.id].push_back(o.token);
    }
  }
  check(order == std::vector<int>({30, 31, 50, 60}), "first the cut off answers, then the long one, then the last");
  check(got == want, "the cut off answers should stay exact");
}

static void too_long_is_refused(const Model& model) {
  Request big = request(1, 100);
  big.prompt.resize(900, 9);
  const size_t enough = bytes(model, 6, 1000, 900);
  Engine fits(model, 6, 15, 200, enough);
  fits.submit(big);
  check(run(fits).at(1).size() == 100, "a request that needs exactly the limit should run");
  check(fits.cache_bytes() < enough / 3, "an empty engine should give its memory back");
  Engine engine(model, 6, 15, 200, enough - 1);
  bool refused = false;
  try {
    engine.submit(big);
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).find("too long") == 0;
  }
  check(refused && engine.idle(), "a request that never fits should be refused at once");
}

static void restore_from_a_copy(const Model& model) { recovery(model, true); }
static void replay_without_a_copy(const Model& model) { recovery(model, false); }

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: engine_test MODEL_DIR\n";
    return 2;
  }
  const Model model(argv[1], mx::float32);
  const std::vector<std::pair<std::string, std::function<void(const Model&)>>> tests = {
      {"everyone is served", everyone_is_served},
      {"rows stay in the size group", rows_stay_in_the_size_group},
      {"first come, first served", first_come_first_served},
      {"answers do not depend on the others", answers_do_not_depend_on_the_others},
      {"stops at a stop token", stops_at_a_stop_token},
      {"restore from a copy", restore_from_a_copy},
      {"replay without a copy", replay_without_a_copy},
      {"continue from copies", continue_from_copies},
      {"pausing is fair and exact", pausing_is_fair_and_exact},
      {"nobody is paused early", nobody_is_paused_early},
      {"new users do not freeze the others", new_users_do_not_freeze_the_others},
      {"memory stays under the limit", memory_stays_under_the_limit},
      {"growing needs little extra", growing_needs_little_extra},
      {"nobody overtakes a long request", nobody_overtakes_a_long_request},
      {"cut off answers go first", cut_off_answers_go_first},
      {"too long is refused", too_long_is_refused},
      {"cancelling leaves the others alone", cancelling_leaves_the_others_alone},
      {"a paused request can be saved", a_paused_request_can_be_saved},
  };
  int passed = 0;
  for (const auto& [name, test] : tests) {
    try {
      test(model);
      std::cout << "pass  " << name << "\n";
      passed++;
    } catch (const std::exception& e) {
      std::cout << "FAIL  " << name << ": " << e.what() << "\n";
    }
  }
  std::cout << "\n" << passed << " of " << tests.size() << " passed\n";
  return passed == static_cast<int>(tests.size()) ? 0 : 1;
}
