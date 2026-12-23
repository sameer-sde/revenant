// The key test: does a request keep its exact answer after a crash?
//
//   crash_test MODEL_DIR PROMPTS.json [bfloat16|float32]
//
// PROMPTS.json: {"prompts": [[ids], ...], "stop": [ids], "run": how many to test,
//                "crash_at": tokens, "max_tokens": n, "pause": true to test pausing}
//
// One engine answers a prompt together with 3 others. We save the request after
// `crash_at` tokens and let that engine finish, to know the right answer. Then a
// second engine, with other requests in it, continues from what was saved. The
// crash is simulated: both engines live in this process.
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

#include <nlohmann/json.hpp>

#include "engine.h"

namespace mx = mlx::core;
using namespace revenant;

struct Case {
  std::string name;
  int rows;          // rows in the second engine
  int others;        // other requests in it
  bool with_cache;   // restore a copy, or replay
  bool expect_same;  // does the size group rule promise the same answer?
  bool pause = false;  // also pause it once in the second engine
  int runs = 0, changed = 0, moved = 0;
};

int main(int argc, char** argv) try {
  if (argc < 3) {
    std::cerr << "usage: crash_test MODEL_DIR PROMPTS.json [bfloat16|float32]\n";
    return 2;
  }
  std::ifstream file(argv[2]);
  const auto j = nlohmann::json::parse(file);
  const auto prompts = j.at("prompts").get<std::vector<std::vector<int>>>();
  const auto stop = j.at("stop").get<std::vector<int>>();
  const int run = j.at("run"), crash_at = j.at("crash_at"), max_tokens = j.at("max_tokens");
  const int count = prompts.size();
  const Model model(argv[1], argc > 3 && std::string(argv[3]) == "float32" ? mx::float32 : mx::bfloat16);
  if (count < 19) {
    throw std::invalid_argument("need at least 19 prompts, so that nobody meets the same neighbours twice");
  }

  std::vector<Case> cases;
  const bool pause = j.value("pause", false);
  for (int rows : {6, 15}) {
    if (pause) cases.push_back({"paused once, " + std::to_string(rows) + " rows", rows, rows - 1, true, true, true});
  }
  for (int rows = 6; rows <= 15 && !pause; rows++) {
    cases.push_back({"restore, " + std::to_string(rows) + " rows, all busy", rows, rows - 1, true, true});
  }
  if (!pause) {
    cases.push_back({"restore, 6 rows, 5 spare", 6, 0, true, true});
    cases.push_back({"replay, 8 rows, all busy", 8, 7, false, true});
  }
  cases.push_back({"restore, 4 rows (wrong group)", 4, 3, true, false});

  const auto begin = std::chrono::steady_clock::now();
  for (int p = 0; p < run; p++) {
    auto request = [&](int i) { return Request{i, prompts[i % count], max_tokens, stop}; };

    Engine first(model);
    for (int i = 0; i < 4; i++) {
      first.submit(request(p + i));
    }
    std::vector<int> want;
    std::vector<mx::array> scores;
    std::optional<Saved> saved;
    while (want.empty() || first.running()) {
      bool done = false;
      for (const auto& o : first.step()) {
        if (o.id == p) {
          want.push_back(o.token);
          scores.push_back(o.scores);
          done = o.done;
        }
      }
      if (done) break;
      if (static_cast<int>(want.size()) == crash_at) saved = first.save(p);
    }
    if (!saved || static_cast<int>(want.size()) < crash_at + 8) {
      std::cout << "prompt " << p + 1 << "/" << run << " skipped, its answer is too short" << std::endl;
      continue;
    }

    for (auto& c : cases) {
      Engine second(model, c.rows, c.rows, c.pause ? 20 : 1000000);
      for (int i = 0; i < c.others; i++) {
        second.submit(request(p + 4 + i));
      }
      while (second.waiting()) second.step();
      auto from = *saved;
      if (!c.with_cache) from.cache.clear();
      second.resume(from);
      if (c.pause) {
        second.submit(request(p + 4 + c.others));  // ours takes the last row, so this one has to wait
      }

      auto got = saved->delivered;
      bool done = false, moved = false, was_paused = false;
      while (!done && got.size() < want.size() && std::equal(got.begin(), got.end(), want.begin())) {
        const auto out = second.step();
        was_paused = was_paused || second.paused() == p;
        for (const auto& o : out) {
          if (o.id == p) {
            moved = moved || !mx::array_equal(o.scores, scores[got.size()]).item<bool>();
            got.push_back(o.token);
            done = o.done;
          }
        }
      }
      if (c.pause && !was_paused) {
        continue;  // it finished, or a row became free, before the pause
      }
      c.runs++;
      c.changed += got != want;
      c.moved += moved;
    }
    const std::chrono::duration<double> spent = std::chrono::steady_clock::now() - begin;
    std::cout << "prompt " << p + 1 << "/" << run << " done, about " << std::fixed << std::setprecision(1)
              << spent.count() / (p + 1) * (run - p - 1) / 60 << " min left" << std::endl;
  }

  std::cout << "\nC++ engine, crash after " << crash_at << " tokens, first engine 6 rows\n\n"
            << std::left << std::setw(32) << "after the crash" << std::setw(12) << "expected" << std::setw(12)
            << "changed" << "scores moved\n";
  bool ok = true;
  for (const auto& c : cases) {
    std::cout << std::setw(32) << c.name << std::setw(12) << (c.expect_same ? "same" : "changes") << std::setw(12)
              << std::to_string(c.changed) + "/" + std::to_string(c.runs) << c.moved << "/" << c.runs << "\n";
    ok = ok && c.runs > 0 && (!c.expect_same || c.moved + c.changed == 0);
  }
  std::cout << (ok ? "\nEvery row expected to stay the same did.\n" : "\nNOT exact: see the rows above.\n");
  return ok ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "error: " << e.what() << "\n";
  return 2;
}
