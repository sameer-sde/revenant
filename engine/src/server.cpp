// HTTP server for the engine.
//
//   revenant_server --model DIR [--port 8080] [--host 127.0.0.1] [--dtype bfloat16]
//                   [--memory-gb 2] [--min-rows 6]
//
// --min-rows below 6 is only for measuring what the size group rule costs: answers are
// then no longer exact.
//
// --memory-gb limits the caches and the reading of prompts, not the weights (3 GB for
// Qwen2.5-1.5B) or the copies kept for other workers (at most 1 GB). 0 is no limit.
//
// POST /generate   {"prompt": [ids], "max_tokens": 200, "stop": [ids], "delivered": [ids]}
//   Streams one JSON object per line: {"token": 123}, and {"token": 5, "done": true}
//   for the last one. "delivered" continues an answer that another server started:
//   those tokens are replayed, and only new ones are sent.
//   A request can be silent for long while it waits, is paused or is replayed, so
//   {"step": 812} is sent every half second, but only if the engine has moved on.
//   A frozen engine is silent, and that is how a router can tell.
//   "key" and "backup" are for the router. Every 32 tokens, the new part of the cache
//   is sent to the worker at the address "backup". A request that comes with
//   "delivered" and the same key then continues from those copies.
// GET /copy?key=   {"tokens": 96}: how far this worker's copies of a request reach.
// POST /copy, POST /copy/drop   Copies from other workers. See copies.h.
// GET /health      {"running": 3, "waiting": 0, "rows": 6, "step": 812,
//                   "restored": 96, "copy_bytes": 0, "cache_bytes": 88080384,
//                   "memory": 0, "peak_memory": 0}   the last two count everything in MLX
//
// "backup" makes this server connect to any address it is given, so only the router
// should be able to reach it.
//
// One thread owns the engine. Connections only pass it messages, and it never
// waits for a connection. One user's problem must not become the engine's problem.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "copies.h"
#include "engine.h"

namespace mx = mlx::core;
using nlohmann::json;
using namespace revenant;

// MLX switches to another attention kernel at 4096 cached tokens, which could
// change answers, so no request may get that long.
constexpr int kMaxLength = 4095;
constexpr int kMaxWaiting = 100;
constexpr double kMemoryGB = 2;
constexpr size_t kMostUnused = 512 << 20;  // freed memory that MLX may keep for itself
constexpr int kMaxConnections = 160;
constexpr int kWriteTimeoutSeconds = 10;
constexpr size_t kMostBody = 16 << 20;  // copies are the big ones, up to 15 MB at FP32

// The tokens on their way from the engine to one connection. It needs no size
// limit of its own: a request has at most kMaxLength tokens, a few bytes each.
class Mailbox {
 public:
  struct Item {
    int token;
    bool done;
  };

  void put(Item item) {
    {
      std::lock_guard lock(mutex_);
      items_.push_back(item);
    }
    ready_.notify_one();
  }

  // Everything that has arrived. Empty if nothing did for a short while.
  std::deque<Item> take() {
    std::unique_lock lock(mutex_);
    ready_.wait_for(lock, std::chrono::milliseconds(100), [&] { return !items_.empty(); });
    return std::exchange(items_, {});
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Item> items_;
};

// A request as it reaches the engine thread.
struct Incoming {
  Saved saved;
  std::string restored;  // cache copies, as bytes. MLX arrays belong to the engine thread
  std::string key, backup;
  std::shared_ptr<Mailbox> mailbox;
};

class EngineThread {
 public:
  // MLX streams belong to a thread, so the model is loaded on the engine's own.
  EngineThread(const std::string& model_dir, mx::Dtype dtype, size_t memory_limit, int min_rows)
      : limit_(memory_limit), min_rows_(min_rows) {
    std::promise<std::pair<int, MemoryRule>> loaded;
    auto about = loaded.get_future();
    thread_ = std::thread([this, model_dir, dtype, loaded = std::move(loaded)]() mutable {
      std::unique_ptr<Model> model;
      try {
        mx::set_cache_limit(kMostUnused);
        model = std::make_unique<Model>(model_dir, dtype);
        loaded.set_value({model->vocabulary(), model->memory_rule(limit_, min_rows_)});
      } catch (...) {
        loaded.set_exception(std::current_exception());
        return;
      }
      try {
        run(*model);
      } catch (const std::exception& e) {
        // A dead process is easy to notice. A server that never answers is not.
        std::cerr << "engine failed: " << e.what() << std::endl;
        std::_Exit(1);
      }
    });
    try {
      std::tie(vocabulary_, rule_) = about.get();
    } catch (...) {
      thread_.join();
      throw;
    }
  }

  ~EngineThread() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_one();
    if (thread_.joinable()) thread_.join();
  }

  int vocabulary() const { return vocabulary_; }
  size_t bytes_per_token() const { return rule_.bytes_per_token; }
  const MemoryRule& rule() const { return rule_; }

  // Returns the request's id, or nothing if too many are waiting.
  std::optional<int> submit(Incoming request) {
    int id;
    {
      std::lock_guard lock(mutex_);
      if (waiting + static_cast<int>(new_.size()) >= kMaxWaiting) return std::nullopt;
      id = request.saved.request.id = next_id_++;
      new_.push_back(std::move(request));
    }
    wake_.notify_one();
    return id;
  }

  void cancel(int id) {
    {
      std::lock_guard lock(mutex_);
      cancelled_.push_back(id);
    }
    wake_.notify_one();
  }

  std::atomic<int> running = 0, waiting = 0, rows = 0;
  std::atomic<long> steps = 0, restored = 0;
  std::atomic<size_t> cache_bytes = 0, memory = 0, peak_memory = 0;

 private:
  struct Open {
    std::shared_ptr<Mailbox> mailbox;
    std::string key;
    CopySender* backup;  // null without one
    std::vector<int> prompt;
  };

  void run(const Model& model) {
    Engine engine(model, min_rows_, Engine::kMaxRows, Engine::kPauseAfter, limit_);
    std::unordered_map<int, Open> open;
    std::unordered_map<std::string, std::unique_ptr<CopySender>> senders;
    auto close = [&](int id, bool finished) {
      const auto it = open.find(id);
      if (it == open.end()) return;
      if (it->second.backup) it->second.backup->drop(it->second.key, finished ? 0 : kKeepSeconds);
      open.erase(it);
    };
    while (true) {
      std::deque<Incoming> fresh;
      std::vector<int> cancelled;
      {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] { return stopping_ || !engine.idle() || !new_.empty() || !cancelled_.empty(); });
        if (stopping_) return;
        fresh.swap(new_);
        cancelled.swap(cancelled_);
        waiting += fresh.size();
      }
      for (auto& n : fresh) {
        CopySender* backup = nullptr;
        if (!n.key.empty() && !n.backup.empty()) {
          auto& sender = senders[n.backup];
          if (!sender) sender = std::make_unique<CopySender>(n.backup);
          backup = sender.get();
        }
        if (!n.restored.empty()) {
          const int tokens = n.restored.size() / bytes_per_token();
          const mx::array raw(reinterpret_cast<const uint8_t*>(n.restored.data()),
                              {static_cast<int>(n.restored.size())}, mx::uint8);
          n.saved.block = mx::reshape(mx::view(raw, model.dtype()), model.block_shape(tokens));
          restored += tokens;
        }
        open[n.saved.request.id] = {std::move(n.mailbox), std::move(n.key), backup, n.saved.request.prompt};
        engine.resume(std::move(n.saved));
      }
      for (const int id : cancelled) {
        engine.cancel(id);
        close(id, false);
      }
      for (const auto& o : engine.step()) {
        open.at(o.id).mailbox->put({o.token, o.done});
        if (o.done) close(o.id, true);
      }
      if (std::any_of(open.begin(), open.end(), [](const auto& x) { return x.second.backup; })) {
        for (auto& c : engine.copy_new(kCopyEvery)) {
          const auto& request = open.at(c.id);
          if (!request.backup) continue;
          request.backup->copy({request.key, request.prompt, c.from, std::move(c.tokens),
                                std::string(reinterpret_cast<const char*>(c.block.data<uint8_t>()), c.block.nbytes())});
        }
      }
      running = engine.running();
      waiting = engine.waiting() + (engine.paused() ? 1 : 0);
      rows = engine.rows();
      cache_bytes = engine.cache_bytes();
      memory = mx::get_active_memory();
      peak_memory = mx::get_peak_memory();
      steps++;
    }
  }

  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Incoming> new_;
  std::vector<int> cancelled_;
  bool stopping_ = false;
  int next_id_ = 0, vocabulary_ = 0;
  const size_t limit_;
  const int min_rows_;
  MemoryRule rule_{};
};

static Incoming read_request(const std::string& body, int vocabulary) {
  const auto j = json::parse(body);
  // One step at a time. When all of this was one nested initializer, GCC freed the
  // finished parts twice if a later field had the wrong type.
  auto prompt = j.at("prompt").get<std::vector<int>>();
  const int max_tokens = j.value("max_tokens", 200);
  auto stop = j.value("stop", std::vector<int>{});
  auto delivered = j.value("delivered", std::vector<int>{});
  auto key = j.value("key", std::string());
  auto backup = j.value("backup", std::string());
  if (key.size() > 100) throw std::invalid_argument("key is too long");
  Saved s{{0, std::move(prompt), max_tokens, std::move(stop)}, std::move(delivered), {}, {}};
  const auto& r = s.request;
  if (r.prompt.empty()) throw std::invalid_argument("prompt is empty");
  if (r.max_tokens < 1) throw std::invalid_argument("max_tokens must be positive");
  if (r.prompt.size() + static_cast<size_t>(r.max_tokens) > kMaxLength) {
    throw std::invalid_argument("prompt and max_tokens together must be at most " + std::to_string(kMaxLength));
  }
  for (const std::vector<int>* ids : {&r.prompt, &std::as_const(s.delivered)}) {
    for (const int id : *ids) {
      if (id < 0 || id >= vocabulary) throw std::invalid_argument("token out of range: " + std::to_string(id));
    }
  }
  if (s.delivered.size() >= static_cast<size_t>(r.max_tokens)) {
    throw std::invalid_argument("delivered already has max_tokens tokens");
  }
  for (const int id : s.delivered) {
    if (std::find(r.stop.begin(), r.stop.end(), id) != r.stop.end()) {
      throw std::invalid_argument("delivered already has a stop token");
    }
  }
  return {std::move(s), {}, std::move(key), std::move(backup), nullptr};
}

static void send_error(httplib::Response& response, int status, const std::string& message) {
  response.status = status;
  response.set_content(json{{"error", message}}.dump() + "\n", "application/json");
}

static int run(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", dtype = "bfloat16";
  int port = 8080;
  double memory_gb = kMemoryGB;
  int min_rows = Engine::kMinRows;
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
    const std::string value = argv[i + 1];
    if (flag == "--model") model_dir = value;
    else if (flag == "--host") host = value;
    else if (flag == "--port") port = std::stoi(value);
    else if (flag == "--dtype") dtype = value;
    else if (flag == "--memory-gb") memory_gb = std::stod(value);
    else if (flag == "--min-rows") min_rows = std::stoi(value);
    else throw std::invalid_argument("unknown option " + flag);
  }
  if (model_dir.empty()) throw std::invalid_argument("--model is required");
  if (dtype != "bfloat16" && dtype != "float32") throw std::invalid_argument("--dtype must be bfloat16 or float32");

  if (!(memory_gb >= 0 && memory_gb < 1e6)) throw std::invalid_argument("--memory-gb must be 0 or more");
  if (min_rows < 1 || min_rows > Engine::kMaxRows) throw std::invalid_argument("--min-rows must be from 1 to 15");

  EngineThread engine(model_dir, dtype == "float32" ? mx::float32 : mx::bfloat16, memory_gb * 1e9, min_rows);

  CopyStore copies(engine.bytes_per_token());

  httplib::Server server;
  server.new_task_queue = [] { return new httplib::ThreadPool(kMaxConnections); };
  // The library's default lets two servers share a port, and each request would go to
  // either of them. This one makes the second server fail to start.
  server.set_socket_options([](socket_t sock) {
    const int yes = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  });
  server.set_write_timeout(kWriteTimeoutSeconds);
  server.set_payload_max_length(kMostBody);
  server.set_tcp_nodelay(true);  // send every token at once

  server.Get("/health", [&](const httplib::Request&, httplib::Response& response) {
    response.set_content(json{{"running", engine.running.load()}, {"waiting", engine.waiting.load()},
                              {"rows", engine.rows.load()}, {"step", engine.steps.load()}, {"restored", engine.restored.load()},
                              {"copy_bytes", copies.bytes()}, {"cache_bytes", engine.cache_bytes.load()},
                              {"memory", engine.memory.load()}, {"peak_memory", engine.peak_memory.load()}}.dump() + "\n", "application/json");
  });

  server.Post("/generate", [&](const httplib::Request& request, httplib::Response& response) {
    Incoming incoming;
    try {
      incoming = read_request(request.body, engine.vocabulary());
    } catch (const std::exception& e) {
      return send_error(response, 400, e.what());
    }
    // Now, or it would stay first in line forever.
    const auto& asked = incoming.saved.request;
    const auto why = engine.rule().too_long(asked.prompt.size(), asked.max_tokens);
    if (!why.empty()) return send_error(response, 400, why);
    if (!incoming.key.empty()) incoming.restored = copies.take(incoming.key, asked.prompt, incoming.saved.delivered);
    const std::string key = incoming.key;
    auto mailbox = incoming.mailbox = std::make_shared<Mailbox>();
    const auto id = engine.submit(std::move(incoming));
    if (!id) return send_error(response, 503, "too many requests are waiting");

    auto finished = std::make_shared<bool>(false);
    using Clock = std::chrono::steady_clock;
    struct Pulse {
      Clock::time_point last;
      long step;
    };
    auto pulse = std::make_shared<Pulse>(Pulse{Clock::now(), engine.steps});
    response.set_chunked_content_provider(
        "application/x-ndjson",
        [&engine, mailbox, finished, pulse](size_t, httplib::DataSink& sink) {
          const auto items = mailbox->take();
          if (items.empty()) {
            const long step = engine.steps;
            if (step == pulse->step || Clock::now() - pulse->last < std::chrono::milliseconds(500)) {
              return sink.is_writable();  // false once the user has left
            }
            *pulse = {Clock::now(), step};
            const auto line = json{{"step", step}}.dump() + "\n";
            return sink.write(line.data(), line.size());
          }
          pulse->last = Clock::now();
          std::string lines;
          for (const auto& item : items) {
            json line = {{"token", item.token}};
            if (item.done) line["done"] = true;
            lines += line.dump() + "\n";
            *finished = item.done;
          }
          if (!sink.write(lines.data(), lines.size())) return false;  // gone, or too slow
          if (*finished) sink.done();
          return true;
        },
        // Called however the connection ends.
        [&engine, &copies, key, id = *id, finished](bool) {
          if (!*finished) engine.cancel(id);
          copies.drop(key, *finished ? 0 : kKeepSeconds);  // some can still arrive after they were taken
        });
  });

  server.Post("/copy", [&](const httplib::Request& request, httplib::Response& response) {
    try {
      copies.add(unpack(request.body, engine.bytes_per_token()));
    } catch (const std::exception& e) {
      send_error(response, 400, e.what());
    }
  });

  server.Get("/copy", [&](const httplib::Request& request, httplib::Response& response) {
    response.set_content(json{{"tokens", copies.have(request.get_param_value("key"))}}.dump() + "\n", "application/json");
  });

  server.Post("/copy/drop", [&](const httplib::Request& request, httplib::Response& response) {
    try {
      const auto j = json::parse(request.body);
      copies.drop(j.at("key").get<std::string>(), std::clamp(j.value("after", 0), 0, kKeepSeconds));
    } catch (const std::exception& e) {
      send_error(response, 400, e.what());
    }
  });

  if (port == 0) {
    port = server.bind_to_any_port(host);
  } else if (!server.bind_to_port(host, port)) {
    port = -1;
  }
  if (port < 0) throw std::runtime_error("cannot listen there. Is the port in use?");
  std::cout << "listening on http://" << host << ":" << port << std::endl;
  return server.listen_after_bind() ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
