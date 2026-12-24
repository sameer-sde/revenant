#pragma once
// Cache copies between workers.
//
// While a worker answers, it sends the new part of the cache to a standby worker
// every kCopyEvery tokens. If it dies, the standby continues from there and replays
// only the tokens after the last copy.
//
// The tokens are the truth and a copy is only a shortcut. Copies may be lost, late,
// repeated or damaged. That makes recovery slower, never wrong: a copy is used only
// if its checksum is right, it was made for the same prompt, and its tokens are the ones
// that were delivered.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace revenant {

constexpr int kCopyEvery = 32;
constexpr int kKeepSeconds = 30;  // for an answer that was cut off

// FNV-1a over 8 bytes at a time. It finds damage, not attacks.
inline uint64_t checksum(const char* data, size_t size) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < size; i += 8) {
    uint64_t word = 0;
    std::memcpy(&word, data + i, std::min<size_t>(8, size - i));
    h = (h ^ word) * 1099511628211ull;
    h ^= h >> 32;
  }
  return h;
}

struct CopyMessage {
  std::string key;
  std::vector<int> prompt;
  int from;
  std::vector<int> tokens;
  std::string bytes;  // tokens.size() * bytes per token
};

// One line of JSON, then the bytes.
inline std::string pack(const CopyMessage& m) {
  const nlohmann::json head = {{"key", m.key}, {"prompt", m.prompt}, {"from", m.from}, {"tokens", m.tokens},
                               {"sum", checksum(m.bytes.data(), m.bytes.size())}};
  return head.dump() + "\n" + m.bytes;
}

inline CopyMessage unpack(const std::string& body, size_t bytes_per_token) {
  const size_t end = body.find('\n');
  if (end == std::string::npos) throw std::invalid_argument("no header line");
  const auto head = nlohmann::json::parse(body.begin(), body.begin() + end);
  CopyMessage m;
  m.key = head.at("key").get<std::string>();
  m.prompt = head.at("prompt").get<std::vector<int>>();
  m.from = head.at("from").get<int>();
  m.tokens = head.at("tokens").get<std::vector<int>>();
  m.bytes = body.substr(end + 1);
  if (m.from < 0 || m.tokens.empty()) throw std::invalid_argument("bad token range");
  if (m.bytes.size() != m.tokens.size() * bytes_per_token) throw std::invalid_argument("wrong size");
  if (checksum(m.bytes.data(), m.bytes.size()) != head.at("sum").get<uint64_t>()) {
    throw std::invalid_argument("damaged: the checksum does not match");
  }
  return m;
}

// Copies this worker keeps for others.
class CopyStore {
 public:
  explicit CopyStore(size_t bytes_per_token, size_t most_bytes = size_t{1} << 30)
      : bytes_per_token_(bytes_per_token), most_bytes_(most_bytes) {}

  void add(CopyMessage m) {
    std::lock_guard lock(mutex_);
    clean();
    auto& r = requests_[m.key];
    r.used = ++clock_;
    r.expires = Clock::time_point::max();
    auto& slot = r.parts[m.from];
    bytes_ += m.bytes.size();
    bytes_ -= slot.bytes.size();
    slot = std::move(m);
    while (bytes_ > most_bytes_) {  // forget the request that was quiet for longest
      forget(std::min_element(requests_.begin(), requests_.end(),
                              [](const auto& a, const auto& b) { return a.second.used < b.second.used; }));
    }
  }

  // Forget a request's copies, now or later. Later is for an answer that was cut off:
  // if the router died, the user will ask again in a moment.
  void drop(const std::string& key, int after_seconds = 0) {
    std::lock_guard lock(mutex_);
    if (const auto it = requests_.find(key); it != requests_.end()) {
      it->second.expires = Clock::now() + std::chrono::seconds(after_seconds);
    }
    clean();
  }

  // How many tokens the copies of a request reach, without checking them.
  int have(const std::string& key) {
    std::lock_guard lock(mutex_);
    clean();
    const auto it = requests_.find(key);
    if (it == requests_.end()) return 0;
    int at = 0;
    for (const auto& [from, part] : it->second.parts) {
      if (from > at) break;
      at = std::max<int>(at, from + part.tokens.size());
    }
    return at;
  }

  // The unbroken run of usable copies from the first delivered token on, as bytes,
  // one token after the other. The request's copies are forgotten.
  //
  // The prompt has to match too. Keys come from clients, so two requests can have the same
  // one, and answers to different questions can begin with the same words.
  std::string take(const std::string& key, const std::vector<int>& prompt, const std::vector<int>& delivered) {
    std::lock_guard lock(mutex_);
    const auto it = requests_.find(key);
    if (it == requests_.end()) return {};
    std::string out;
    // The last delivered token was never fed back, so no cache entry counts for it.
    // Copies can also be ahead of what was delivered: tokens were on their way when
    // the worker died. Those entries are cut off.
    const size_t most = delivered.empty() ? 0 : delivered.size() - 1;
    size_t at = 0;
    for (const auto& [start, part] : it->second.parts) {
      const size_t from = start, end = std::min(from + part.tokens.size(), most);
      if (from > at) break;     // a gap
      if (end <= at) continue;  // nothing new
      if (part.prompt != prompt) break;
      if (!std::equal(part.tokens.begin() + (at - from), part.tokens.begin() + (end - from), delivered.begin() + at)) break;
      out.append(part.bytes, (at - from) * bytes_per_token_, (end - at) * bytes_per_token_);
      at = end;
    }
    forget(it);
    return out;
  }

  size_t bytes() {
    std::lock_guard lock(mutex_);
    clean();
    return bytes_;
  }

 private:
  using Clock = std::chrono::steady_clock;
  struct OneRequest {
    std::map<int, CopyMessage> parts;  // by first token
    long used = 0;
    Clock::time_point expires = Clock::time_point::max();
  };
  using Requests = std::unordered_map<std::string, OneRequest>;

  void clean() {
    const auto now = Clock::now();
    for (auto it = requests_.begin(); it != requests_.end();) {
      const auto next = std::next(it);
      if (it->second.expires <= now) forget(it);
      it = next;
    }
  }

  void forget(Requests::iterator it) {
    for (const auto& [_, part] : it->second.parts) bytes_ -= part.bytes.size();
    requests_.erase(it);
  }

  const size_t bytes_per_token_, most_bytes_;
  std::mutex mutex_;
  Requests requests_;
  size_t bytes_ = 0;
  long clock_ = 0;
};

// Sends messages to one other worker, in order, on its own thread. The engine
// never waits for it.
class CopySender {
 public:
  explicit CopySender(const std::string& url) : client_(url) {
    client_.set_connection_timeout(1);
    client_.set_read_timeout(2);
    client_.set_write_timeout(2);
    client_.set_keep_alive(true);
    client_.set_tcp_nodelay(true);
    thread_ = std::thread([this] { run(); });
  }

  ~CopySender() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    wake_.notify_one();
    thread_.join();
  }

  void copy(CopyMessage m) { push({false, std::move(m)}); }
  void drop(std::string key, int after_seconds) { push({true, {std::move(key), {}, after_seconds, {}, {}}}); }

 private:
  struct Item {
    bool drop;  // `from` is then the number of seconds to wait
    CopyMessage message;
  };

  void push(Item item) {
    {
      std::lock_guard lock(mutex_);
      if (stopping_) return;
      waiting_bytes_ += item.message.bytes.size();
      queue_.push_back(std::move(item));
      // The other side is gone or too slow. Later copies will have a gap before them
      // and not be used, which only means a longer replay.
      if (waiting_bytes_ > kMostWaiting) {
        queue_.clear();
        waiting_bytes_ = 0;
      }
    }
    wake_.notify_one();
  }

  void run() {
    while (true) {
      Item item;
      {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_) return;
        item = std::move(queue_.front());
        queue_.pop_front();
        waiting_bytes_ -= item.message.bytes.size();
      }
      const std::string path = item.drop ? "/copy/drop" : "/copy";
      const std::string body = item.drop ? nlohmann::json{{"key", item.message.key}, {"after", item.message.from}}.dump() : pack(item.message);
      // A lost copy makes the later ones useless, so it is worth a second try.
      for (int i = 0; i < 3; i++) {
        const auto r = client_.Post(path, body, "application/octet-stream");
        if (r && r->status < 500) break;
        std::unique_lock lock(mutex_);
        if (wake_.wait_for(lock, std::chrono::milliseconds(100), [&] { return stopping_; })) return;
      }
    }
  }

  static constexpr size_t kMostWaiting = 64 << 20;

  httplib::Client client_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Item> queue_;
  size_t waiting_bytes_ = 0;
  bool stopping_ = false;
  std::thread thread_;
};

}  // namespace revenant
