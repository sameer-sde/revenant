// HTTP server for the engine.
//
//   revenant_server --model DIR [--port 8080] [--host 127.0.0.1] [--dtype bfloat16]
//
// POST /generate   {"prompt": [ids], "max_tokens": 200, "stop": [ids], "delivered": [ids]}
//   Streams one JSON object per line: {"token": 123}, and {"token": 5, "done": true}
//   for the last one. "delivered" continues an answer that another server started:
//   those tokens are replayed, and only new ones are sent.
//   A request can be silent for long while it waits, is paused or is replayed, so
//   {"step": 812} is sent every half second, but only if the engine has moved on.
//   A frozen engine is silent, and that is how a router can tell.
// GET /health      {"running": 3, "waiting": 0, "rows": 6, "step": 812}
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
#include <unordered_map>
#include <utility>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "engine.h"

namespace mx = mlx::core;
using nlohmann::json;
using namespace revenant;

// MLX switches to another attention kernel at 4096 cached tokens, which could
// change answers, so no request may get that long.
constexpr int kMaxLength = 4095;
constexpr int kMaxWaiting = 100;
constexpr int kMaxConnections = 160;
constexpr int kWriteTimeoutSeconds = 10;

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

class EngineThread {
 public:
  // MLX streams belong to a thread, so the model is loaded on the engine's own.
  EngineThread(const std::string& model_dir, mx::Dtype dtype) {
    std::promise<int> loaded;
    auto vocabulary = loaded.get_future();
    thread_ = std::thread([this, model_dir, dtype, loaded = std::move(loaded)]() mutable {
      std::unique_ptr<Model> model;
      try {
        model = std::make_unique<Model>(model_dir, dtype);
        loaded.set_value(model->vocabulary());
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
      vocabulary_ = vocabulary.get();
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

  // Returns the request's id, or nothing if too many are waiting.
  std::optional<int> submit(Saved saved, std::shared_ptr<Mailbox> mailbox) {
    int id;
    {
      std::lock_guard lock(mutex_);
      if (waiting + static_cast<int>(new_.size()) >= kMaxWaiting) return std::nullopt;
      id = saved.request.id = next_id_++;
      new_.push_back({std::move(saved), std::move(mailbox)});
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
  std::atomic<long> steps = 0;

 private:
  struct New {
    Saved saved;
    std::shared_ptr<Mailbox> mailbox;
  };

  void run(const Model& model) {
    Engine engine(model);
    std::unordered_map<int, std::shared_ptr<Mailbox>> mailboxes;
    while (true) {
      std::deque<New> fresh;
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
        mailboxes[n.saved.request.id] = std::move(n.mailbox);
        engine.resume(std::move(n.saved));
      }
      for (const int id : cancelled) {
        engine.cancel(id);
        mailboxes.erase(id);
      }
      for (const auto& o : engine.step()) {
        const auto box = mailboxes.find(o.id);
        box->second->put({o.token, o.done});
        if (o.done) mailboxes.erase(box);
      }
      running = engine.running();
      waiting = engine.waiting() + (engine.paused() ? 1 : 0);
      rows = engine.rows();
      steps++;
    }
  }

  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<New> new_;
  std::vector<int> cancelled_;
  bool stopping_ = false;
  int next_id_ = 0, vocabulary_ = 0;
};

static Saved read_request(const std::string& body, int vocabulary) {
  const auto j = json::parse(body);
  // One step at a time. When all of this was one nested initializer, GCC freed the
  // finished parts twice if a later field had the wrong type.
  auto prompt = j.at("prompt").get<std::vector<int>>();
  const int max_tokens = j.value("max_tokens", 200);
  auto stop = j.value("stop", std::vector<int>{});
  auto delivered = j.value("delivered", std::vector<int>{});
  Saved s{{0, std::move(prompt), max_tokens, std::move(stop)}, std::move(delivered), {}};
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
  return s;
}

static void send_error(httplib::Response& response, int status, const std::string& message) {
  response.status = status;
  response.set_content(json{{"error", message}}.dump() + "\n", "application/json");
}

static int run(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", dtype = "bfloat16";
  int port = 8080;
  for (int i = 1; i < argc; i += 2) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
    const std::string value = argv[i + 1];
    if (flag == "--model") model_dir = value;
    else if (flag == "--host") host = value;
    else if (flag == "--port") port = std::stoi(value);
    else if (flag == "--dtype") dtype = value;
    else throw std::invalid_argument("unknown option " + flag);
  }
  if (model_dir.empty()) throw std::invalid_argument("--model is required");
  if (dtype != "bfloat16" && dtype != "float32") throw std::invalid_argument("--dtype must be bfloat16 or float32");

  EngineThread engine(model_dir, dtype == "float32" ? mx::float32 : mx::bfloat16);

  httplib::Server server;
  server.new_task_queue = [] { return new httplib::ThreadPool(kMaxConnections); };
  // The library's default lets two servers share a port, and each request would go to
  // either of them. This one makes the second server fail to start.
  server.set_socket_options([](socket_t sock) {
    const int yes = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  });
  server.set_write_timeout(kWriteTimeoutSeconds);
  server.set_payload_max_length(1 << 20);
  server.set_tcp_nodelay(true);  // send every token at once

  server.Get("/health", [&](const httplib::Request&, httplib::Response& response) {
    response.set_content(json{{"running", engine.running.load()}, {"waiting", engine.waiting.load()},
                              {"rows", engine.rows.load()}, {"step", engine.steps.load()}}.dump() + "\n", "application/json");
  });

  server.Post("/generate", [&](const httplib::Request& request, httplib::Response& response) {
    Saved saved;
    try {
      saved = read_request(request.body, engine.vocabulary());
    } catch (const std::exception& e) {
      return send_error(response, 400, e.what());
    }
    auto mailbox = std::make_shared<Mailbox>();
    const auto id = engine.submit(std::move(saved), mailbox);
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
        [&engine, id = *id, finished](bool) {
          if (!*finished) engine.cancel(id);
        });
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
