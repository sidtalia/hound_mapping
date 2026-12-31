// The same file is hound_mapping/dora/timings.hpp and composite_sensing/include/composite_sensing/timings.hpp: keep the two in sync.
// How long the parts of a node take. The health message carries p50 and p95 of each part's last 500 runs.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace hound_mapping {

class Timings {
 public:
  /// The process's timings. Safe from every thread.
  static Timings& get() {
    static Timings t;
    return t;
  }

  void add(const std::string& part, double ms) {
    std::lock_guard<std::mutex> lock(mu_);
    Part& p = parts_[part];
    if (p.ms.size() < kKeep) {
      p.ms.push_back(static_cast<float>(ms));
    } else {
      p.ms[p.n % kKeep] = static_cast<float>(ms);
    }
    ++p.n;
  }

  /// {"time <part>", "p50 1.23 p95 4.56 n 789"}: ms, and the number of runs since the start.
  std::vector<std::pair<std::string, std::string>> values() const {
    std::map<std::string, Part> parts;
    {
      std::lock_guard<std::mutex> lock(mu_);  // the sorting below must not hold up add()
      parts = parts_;
    }
    std::vector<std::pair<std::string, std::string>> out;
    for (auto& [name, p] : parts) {
      std::sort(p.ms.begin(), p.ms.end());
      const auto at = [&v = p.ms](double q) { return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5)]; };
      char text[80];
      std::snprintf(text, sizeof(text), "p50 %.3f p95 %.3f n %llu", at(0.5), at(0.95), static_cast<unsigned long long>(p.n));
      out.emplace_back("time " + name, text);
    }
    return out;
  }

 private:
  static constexpr size_t kKeep = 500;
  struct Part {
    std::vector<float> ms;
    uint64_t n{0};
  };
  mutable std::mutex mu_;
  std::map<std::string, Part> parts_;
};

/// Times the rest of its scope.
class Timed {
 public:
  explicit Timed(const char* part) : part_(part) {}
  ~Timed() {
    Timings::get().add(part_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count());
  }
  Timed(const Timed&) = delete;
  Timed& operator=(const Timed&) = delete;

 private:
  const char* part_;
  std::chrono::steady_clock::time_point t0_{std::chrono::steady_clock::now()};
};

}  // namespace hound_mapping
