#include "hound_mapping/prior_columns_gpu.hpp"

#include <cuda_runtime.h>

#include <cctype>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

namespace hound_mapping {
namespace {

bool readAll(const std::string& path, std::vector<char>* out, size_t expect, std::string* msg) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    *msg = "cannot open " + path;
    return false;
  }
  const size_t n = static_cast<size_t>(f.tellg());
  if (n != expect) {
    *msg = path + ": " + std::to_string(n) + " bytes, expected " + std::to_string(expect);
    return false;
  }
  out->resize(n);
  f.seekg(0);
  f.read(out->data(), static_cast<std::streamsize>(n));
  return static_cast<bool>(f);
}

/// Top-level "key: value" lines of store.yaml (scalars only; nested blocks are skipped).
std::map<std::string, std::string> topScalars(const std::string& path) {
  std::map<std::string, std::string> kv;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == ' ' || line[0] == '#' || line[0] == '-') continue;
    const auto c = line.find(':');
    if (c == std::string::npos) continue;
    std::string v = line.substr(c + 1);
    const auto b = v.find_first_not_of(' ');
    kv[line.substr(0, c)] = b == std::string::npos ? "" : v.substr(b);
  }
  return kv;
}

template <typename T>
bool upload(const std::string& path, size_t count, const T** dev, size_t* bytes, std::string* msg) {
  std::vector<char> buf;
  if (!readAll(path, &buf, count * sizeof(T), msg)) return false;
  void* p = nullptr;
  if (cudaMalloc(&p, buf.size()) != cudaSuccess || cudaMemcpy(p, buf.data(), buf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
    *msg = "cuda alloc/copy failed for " + path;
    if (p) cudaFree(p);
    return false;
  }
  *dev = static_cast<const T*>(p);
  *bytes += buf.size();
  return true;
}

}  // namespace

PriorColumnsGpu::~PriorColumnsGpu() { release(); }

void PriorColumnsGpu::release() {
  for (const void* p : {static_cast<const void*>(d_.start), static_cast<const void*>(d_.z_lo),
                        static_cast<const void*>(d_.z_hi), static_cast<const void*>(d_.pal),
                        static_cast<const void*>(d_.z_std_cm), static_cast<const void*>(d_.pal_lethal),
                        static_cast<const void*>(d_.cell_from_prior), static_cast<const void*>(d_.counters),
                        static_cast<const void*>(d_.pal_lo_chan), static_cast<const void*>(d_.cell_sigma)}) {
    if (p) cudaFree(const_cast<void*>(p));
  }
  const PriorColumnsDev keep = d_;
  d_ = PriorColumnsDev{};
  d_.tx = keep.tx; d_.ty = keep.ty; d_.tz = keep.tz; d_.yaw = keep.yaw;
  d_.sigma_xy = keep.sigma_xy; d_.sigma_tz = keep.sigma_tz; d_.live_sigma = keep.live_sigma; d_.gate_k = keep.gate_k;
  d_.semantic_z_tol = keep.semantic_z_tol;
  palette_concepts_.clear();
  phrase_to_concept_.clear();
  n_palette_ = 0;
  cell_cap_ = 0;
  bytes_ = 0;
  n_ranges_ = 0;
}

bool PriorColumnsGpu::load(const std::string& dir, std::string* msg) {
  release();
  auto kv = topScalars(dir + "/store.yaml");
  for (const char* k : {"width", "height", "res", "n_ranges", "n_palette"}) {
    if (!kv.count(k)) {
      *msg = dir + "/store.yaml: missing " + std::string(k);
      return false;
    }
  }
  const int W = std::stoi(kv["width"]), H = std::stoi(kv["height"]);
  const long long R = std::stoll(kv["n_ranges"]);
  const int P = std::stoi(kv["n_palette"]);
  const size_t cells = static_cast<size_t>(W) * static_cast<size_t>(H);
  bool ok = upload(dir + "/start.bin", cells + 1, &d_.start, &bytes_, msg) &&
            upload(dir + "/z_lo.bin", static_cast<size_t>(R), &d_.z_lo, &bytes_, msg) &&
            upload(dir + "/z_hi.bin", static_cast<size_t>(R), &d_.z_hi, &bytes_, msg) &&
            upload(dir + "/pal.bin", static_cast<size_t>(R), &d_.pal, &bytes_, msg) &&
            upload(dir + "/z_std_cm.bin", static_cast<size_t>(R), &d_.z_std_cm, &bytes_, msg) &&
            upload(dir + "/palette_lethal.bin", static_cast<size_t>(P), &d_.pal_lethal, &bytes_, msg);
  if (!ok) {
    release();
    return false;
  }
  // semantic palette (concept order) and concept phrases, for setChannels
  {
    std::vector<char> buf;
    if (!readAll(dir + "/palette_logodds.bin", &buf, static_cast<size_t>(P) * 64, msg)) {
      release();
      return false;
    }
    palette_concepts_.assign(buf.begin(), buf.end());
    n_palette_ = P;
    d_.n_palette = P;
    std::ifstream f(dir + "/concepts.tsv");
    std::string line;
    int k = 0;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto tab = line.find('\t');
      std::string rest = tab == std::string::npos ? line : line.substr(tab + 1);
      std::stringstream ss(rest);
      std::string ph;
      while (std::getline(ss, ph, '|')) {
        for (auto& ch : ph) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (!ph.empty()) phrase_to_concept_[ph] = k;
      }
      ++k;
    }
    if (k != 64) {
      *msg = dir + "/concepts.tsv: " + std::to_string(k) + " concepts, expected 64";
      release();
      return false;
    }
  }
  if (cudaMalloc(&d_.counters, 4 * sizeof(uint32_t)) != cudaSuccess) {
    *msg = "cuda alloc counters";
    release();
    return false;
  }
  d_.width = W;
  d_.height = H;
  d_.res = std::stof(kv["res"]);
  d_.enabled = 1;
  n_ranges_ = R;
  std::ostringstream o;
  o << "prior columns " << dir << ": " << W << "x" << H << " cells @ " << d_.res << " m, " << R << " ranges, "
    << P << " palette rows, " << bytes_ / 1e6 << " MB on GPU (E0 " << kv["E0"] << ", N0 " << kv["N0"] << ")";
  *msg = o.str();
  return true;
}

int PriorColumnsGpu::setChannels(const std::vector<std::string>& phrases, std::string* unmatched) {
  if (!d_.start) return 0;   // loaded is enough: the prompts often come before the first map_odom switches the prior on
  std::vector<int> concept_of(64, -1);
  int matched = 0;
  for (size_t c = 0; c < phrases.size() && c < 64; ++c) {
    std::string p = phrases[c];
    const auto b = p.find_first_not_of(" \t"), e = p.find_last_not_of(" \t");
    p = b == std::string::npos ? "" : p.substr(b, e - b + 1);
    for (auto& ch : p) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    const auto it = phrase_to_concept_.find(p);
    if (it != phrase_to_concept_.end()) {
      concept_of[c] = it->second;
      ++matched;
    } else if (unmatched) {
      *unmatched += " '" + phrases[c] + "'";
    }
  }
  std::vector<int8_t> t(static_cast<size_t>(n_palette_) * 64, 0);
  for (int r = 0; r < n_palette_; ++r)
    for (int c = 0; c < 64; ++c)
      if (concept_of[c] >= 0) t[r * 64 + c] = palette_concepts_[r * 64 + concept_of[c]];
  if (!d_.pal_lo_chan) {
    void* p = nullptr;
    cudaMalloc(&p, t.size());
    d_.pal_lo_chan = static_cast<const int8_t*>(p);
  }
  cudaMemcpy(const_cast<int8_t*>(d_.pal_lo_chan), t.data(), t.size(), cudaMemcpyHostToDevice);
  return matched;
}

void PriorColumnsGpu::ensureCells(int n) {
  if (n <= cell_cap_) return;
  if (d_.cell_from_prior) cudaFree(d_.cell_from_prior);
  d_.cell_from_prior = nullptr;
  cudaMalloc(&d_.cell_from_prior, static_cast<size_t>(n));
  if (d_.cell_sigma) cudaFree(d_.cell_sigma);
  d_.cell_sigma = nullptr;
  cudaMalloc(&d_.cell_sigma, static_cast<size_t>(n) * sizeof(float));
  cell_cap_ = n;
}

}  // namespace hound_mapping
