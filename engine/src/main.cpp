// Generate the answer to one prompt, always taking the top token.
//
//   revenant --model DIR --tokens 1,2,3 [--max-tokens 200] [--stop 4,5]
//            [--dtype bfloat16] [--logits FILE.safetensors]
//
// Prints the new token ids. --logits also saves the scores behind every one of
// them, so they can be compared bit by bit with another implementation.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "model.h"

namespace mx = mlx::core;

static std::vector<int> parse_ids(const std::string& text) {
  std::vector<int> ids;
  std::stringstream in(text);
  for (std::string part; std::getline(in, part, ',');) {
    ids.push_back(std::stoi(part));
  }
  return ids;
}

static int run(int argc, char** argv) {
  std::string model_dir, logits_file, dtype = "bfloat16";
  std::vector<int> prompt, stop;
  int max_tokens = 200;
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) {
      throw std::invalid_argument("missing value for " + flag);
    }
    const std::string value = argv[i + 1];
    if (flag == "--model") model_dir = value;
    else if (flag == "--tokens") prompt = parse_ids(value);
    else if (flag == "--stop") stop = parse_ids(value);
    else if (flag == "--max-tokens") max_tokens = std::stoi(value);
    else if (flag == "--dtype") dtype = value;
    else if (flag == "--logits") logits_file = value;
    else throw std::invalid_argument("unknown option " + flag);
  }
  if (model_dir.empty() || prompt.empty() || max_tokens < 1) {
    throw std::invalid_argument("--model, --tokens and a positive --max-tokens are required");
  }
  if (dtype != "bfloat16" && dtype != "float32") {
    throw std::invalid_argument("--dtype must be bfloat16 or float32");
  }

  const revenant::Model model(model_dir, dtype == "float32" ? mx::float32 : mx::bfloat16);
  auto cache = model.new_cache();
  std::vector<mx::array> scores;

  // Feed tokens, and return the scores for the one that comes next.
  auto step = [&](const std::vector<int>& ids) {
    const int n = ids.size();
    const auto all = model.forward(mx::array(ids.data(), {1, n}, mx::int32), cache);
    const auto last = mx::astype(mx::reshape(mx::slice(all, {0, all.shape(1) - 1, 0}, {1, all.shape(1), all.shape(2)}), {-1}), mx::float32);
    std::vector<mx::array> work = {last};
    for (const auto& layer : cache) {
      layer.collect(work);
    }
    mx::eval(work);
    return last;
  };

  auto logits = step(prompt);
  const auto start = std::chrono::steady_clock::now();
  int count = 0;
  while (true) {
    const int token = mx::argmax(logits).item<uint32_t>();
    std::cout << (count ? " " : "") << token << std::flush;
    count++;
    if (!logits_file.empty()) {
      scores.push_back(logits);
    }
    if (count >= max_tokens || std::count(stop.begin(), stop.end(), token)) {
      break;
    }
    logits = step({token});
  }
  std::cout << "\n";

  const std::chrono::duration<double, std::milli> spent = std::chrono::steady_clock::now() - start;
  if (count > 1) {
    std::cerr << spent.count() / (count - 1) << " ms per token\n";
  }
  if (!logits_file.empty()) {
    mx::save_safetensors(logits_file, {{"logits", mx::stack(scores)}});
  }
  return 0;
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
