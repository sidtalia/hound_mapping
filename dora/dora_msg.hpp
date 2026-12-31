// Self-describing dora messages in C++ (same wire format as perception_models/dora_io.py):
//   length-1 Arrow struct array {"_type": str, "_v": 1, "body": <tree>}
//   numpy array  -> {"__nd__": true, "data": bytes, "shape": [int], "dtype": "<f4"}
//   list         -> {"__list__": true, "items": {"i0": ..., "i1": ...}}
// Read with View (zero-copy for array data), write with the arr_* helpers and encode().
#pragma once

#include <arrow/api.h>
#include <arrow/c/bridge.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <dora-node-api.h>

namespace hound_mapping::dora_msg {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline void check(const arrow::Status& s) {
  if (!s.ok()) throw Error(s.ToString());
}
template <class T>
T take(arrow::Result<T> r) {
  if (!r.ok()) throw Error(r.status().ToString());
  return r.MoveValueUnsafe();
}

/// Array data inside a message. `data` points into the Arrow buffer (valid while the View's message lives).
struct Nd {
  const uint8_t* data{nullptr};
  size_t nbytes{0};
  std::vector<int64_t> shape;
  std::string dtype;
  size_t count() const {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    return n;
  }
  template <class T>
  const T* as() const {
    return reinterpret_cast<const T*>(data);
  }
};

/// Read access to one node of a decoded tree.
class View {
 public:
  View() = default;
  explicit View(std::shared_ptr<arrow::Scalar> s) : s_(std::move(s)) {}

  bool has(const std::string& key) const {
    if (!s_ || s_->type->id() != arrow::Type::STRUCT) return false;
    auto r = std::static_pointer_cast<arrow::StructScalar>(s_)->field(arrow::FieldRef(key));
    return r.ok() && (*r)->is_valid;
  }
  View operator[](const std::string& key) const {
    if (!s_ || s_->type->id() != arrow::Type::STRUCT) throw Error("not a struct (key " + key + ")");
    auto r = std::static_pointer_cast<arrow::StructScalar>(s_)->field(arrow::FieldRef(key));
    if (!r.ok()) throw Error("missing key '" + key + "'");
    return View(*r);
  }
  double f64() const {
    switch (s_->type->id()) {
      case arrow::Type::DOUBLE: return std::static_pointer_cast<arrow::DoubleScalar>(s_)->value;
      case arrow::Type::FLOAT: return std::static_pointer_cast<arrow::FloatScalar>(s_)->value;
      case arrow::Type::INT64: return static_cast<double>(std::static_pointer_cast<arrow::Int64Scalar>(s_)->value);
      default: throw Error("not a number: " + s_->type->ToString());
    }
  }
  int64_t i64() const {
    if (s_->type->id() == arrow::Type::INT64) return std::static_pointer_cast<arrow::Int64Scalar>(s_)->value;
    return static_cast<int64_t>(f64());
  }
  bool boolean() const { return std::static_pointer_cast<arrow::BooleanScalar>(s_)->value; }
  std::string str() const { return std::static_pointer_cast<arrow::BaseBinaryScalar>(s_)->value->ToString(); }

  /// Number of items of a {"__list__": true, "items": {...}} node (items may be null for an empty list).
  size_t list_size() const {
    if (!has("items")) return 0;
    return std::static_pointer_cast<arrow::StructScalar>((*this)["items"].s_)->value.size();
  }
  View at(size_t i) const { return (*this)["items"]["i" + std::to_string(i)]; }

  Nd nd() const {
    Nd out;
    auto bin = std::static_pointer_cast<arrow::BaseBinaryScalar>((*this)["data"].s_);
    out.data = bin->value->data();
    out.nbytes = static_cast<size_t>(bin->value->size());
    out.dtype = (*this)["dtype"].str();
    auto shape = std::static_pointer_cast<arrow::ListScalar>((*this)["shape"].s_)->value;
    auto ints = std::static_pointer_cast<arrow::Int64Array>(shape);
    for (int64_t i = 0; i < ints->length(); ++i) out.shape.push_back(ints->Value(i));
    return out;
  }

 private:
  std::shared_ptr<arrow::Scalar> s_;
};

struct Message {
  std::string type;
  View body;
  std::shared_ptr<arrow::Array> keep;  // owns the buffers the Views point into
};

inline Message decode(const std::shared_ptr<arrow::Array>& arr) {
  if (arr->length() != 1 || arr->type_id() != arrow::Type::STRUCT) throw Error("expected a length-1 struct array");
  View root(take(arr->GetScalar(0)));
  if (!root.has("_type") || !root.has("body")) throw Error("not a self-describing message");
  if (root["_v"].i64() != 1) throw Error("unsupported codec version");
  return {root["_type"].str(), root["body"], arr};
}

// ----------------------------------------------------------------------------- writing
using ArrPtr = std::shared_ptr<arrow::Array>;
using Field = std::pair<std::string, ArrPtr>;

inline ArrPtr arr_f64(double v) {
  arrow::DoubleBuilder b;
  check(b.Append(v));
  return take(b.Finish());
}
inline ArrPtr arr_i64(int64_t v) {
  arrow::Int64Builder b;
  check(b.Append(v));
  return take(b.Finish());
}
inline ArrPtr arr_bool(bool v) {
  arrow::BooleanBuilder b;
  check(b.Append(v));
  return take(b.Finish());
}
inline ArrPtr arr_str(const std::string& v) {
  arrow::StringBuilder b;
  check(b.Append(v));
  return take(b.Finish());
}
inline ArrPtr arr_struct(const std::vector<Field>& fields) {
  std::vector<ArrPtr> children;
  std::vector<std::string> names;
  for (const auto& f : fields) {
    names.push_back(f.first);
    children.push_back(f.second);
  }
  return take(arrow::StructArray::Make(children, names));
}
/// numpy-style array; dtype like "<f4", "<f8", "|u1".
inline ArrPtr arr_nd(const void* data, size_t nbytes, const std::vector<int64_t>& shape, const std::string& dtype) {
  arrow::BinaryBuilder bin;
  check(bin.Append(static_cast<const uint8_t*>(data), static_cast<int32_t>(nbytes)));
  auto shape_builder = std::make_shared<arrow::Int64Builder>();
  arrow::ListBuilder lb(arrow::default_memory_pool(), shape_builder);
  check(lb.Append());
  for (auto d : shape) check(shape_builder->Append(d));
  return arr_struct({{"__nd__", arr_bool(true)},
                     {"data", take(bin.Finish())},
                     {"shape", take(lb.Finish())},
                     {"dtype", arr_str(dtype)}});
}

inline ArrPtr arr_list(const std::vector<ArrPtr>& items) {
  std::vector<Field> f;
  for (size_t i = 0; i < items.size(); ++i) f.push_back({"i" + std::to_string(i), items[i]});
  return arr_struct({{"__list__", arr_bool(true)},
                     {"items", f.empty() ? std::make_shared<arrow::NullArray>(1) : arr_struct(f)}});
}
/// One entry of the "status" list of a "diagnostics" message; level 0 ok, 1 warning, 2 error (as in ROS).
inline ArrPtr arr_status(const std::string& name, int level, const std::string& message,
                         const std::vector<std::pair<std::string, std::string>>& values) {
  std::vector<ArrPtr> kv;
  for (const auto& [key, value] : values) kv.push_back(arr_struct({{"key", arr_str(key)}, {"value", arr_str(value)}}));
  return arr_struct({{"name", arr_str(name)}, {"level", arr_i64(level)}, {"message", arr_str(message)}, {"values", arr_list(kv)}});
}

inline ArrPtr encode(const std::string& type, const std::vector<Field>& body) {
  return arr_struct({{"_type", arr_str(type)}, {"_v", arr_i64(1)}, {"body", arr_struct(body)}});
}

// ----------------------------------------------------------------------------- node
class Node {
 public:
  Node() : node_(init_dora_node()) {}

  /// Next event. For an input, `id` is the input id and `msg` the decoded message.
  /// An input that is not a self-describing message throws Error (the event is consumed).
  enum class Ev { Input, Stop, Other };
  Ev next(std::string* id, Message* msg) {
    auto event = next_event(node_.events);
    switch (event_type(event)) {
      case DoraEventType::Input: break;
      case DoraEventType::Stop:
      case DoraEventType::AllInputsClosed:
      case DoraEventType::Error: return Ev::Stop;
      default: return Ev::Other;
    }
    ArrowArray c_array;
    ArrowSchema c_schema;
    auto info = event_as_arrow_input_with_info(std::move(event), reinterpret_cast<uint8_t*>(&c_array),
                                               reinterpret_cast<uint8_t*>(&c_schema));
    if (!info.error.empty()) throw Error(std::string(info.error));
    *id = std::string(info.id);
    auto arr = take(arrow::ImportArray(&c_array, &c_schema));
    *msg = decode(arr);
    return Ev::Input;
  }

  /// Thread-safe: callers from several threads are serialised here.
  void send(const std::string& id, const ArrPtr& arr, rust::Box<Metadata> meta) {
    ArrowArray c_array;
    ArrowSchema c_schema;
    check(arrow::ExportArray(*arr, &c_array, &c_schema));
    std::lock_guard<std::mutex> lock(send_mu_);
    auto res = send_arrow_output(node_.send_output, rust::String(id), reinterpret_cast<uint8_t*>(&c_array),
                                 reinterpret_cast<uint8_t*>(&c_schema), std::move(meta));
    if (!res.error.empty()) throw Error(std::string(res.error));
  }
  void send(const std::string& id, const ArrPtr& arr) { send(id, arr, new_metadata()); }

 private:
  DoraNode node_;
  std::mutex send_mu_;
};

}  // namespace hound_mapping::dora_msg
