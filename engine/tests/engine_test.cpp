// Tests for the scheduler, on a tiny model.   engine_test MODEL_DIR
#include <functional>
#include <iostream>
#include <map>
#include <set>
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
