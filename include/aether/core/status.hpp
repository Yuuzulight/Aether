#pragma once

#include <string>
#include <utility>
#include <variant>

namespace aether {

enum class ErrorCode {
  Ok = 0,
  InvalidArgument,
  IoError,
  ParseError,
  BoundsError,
  IntegrityError,
  OutOfMemory,
  Unimplemented,
  Cancelled,
  InternalError,
};

inline const char* error_code_name(ErrorCode code) {
  switch (code) {
    case ErrorCode::Ok: return "Ok";
    case ErrorCode::InvalidArgument: return "InvalidArgument";
    case ErrorCode::IoError: return "IoError";
    case ErrorCode::ParseError: return "ParseError";
    case ErrorCode::BoundsError: return "BoundsError";
    case ErrorCode::IntegrityError: return "IntegrityError";
    case ErrorCode::OutOfMemory: return "OutOfMemory";
    case ErrorCode::Unimplemented: return "Unimplemented";
    case ErrorCode::Cancelled: return "Cancelled";
    case ErrorCode::InternalError: return "InternalError";
  }
  return "Unknown";
}

struct Status {
  ErrorCode code = ErrorCode::Ok;
  std::string message;

  static Status ok() { return Status{ErrorCode::Ok, {}}; }
  static Status err(ErrorCode c, std::string msg) {
    return Status{c, std::move(msg)};
  }

  bool is_ok() const { return code == ErrorCode::Ok; }
  explicit operator bool() const { return is_ok(); }

  std::string to_string() const {
    if (is_ok()) return "Ok";
    return std::string(error_code_name(code)) + ": " + message;
  }
};

template <typename T>
class Result {
 public:
  Result(T value) : data_(std::move(value)) {}
  Result(Status status) : data_(std::move(status)) {}

  bool is_ok() const { return std::holds_alternative<T>(data_); }
  explicit operator bool() const { return is_ok(); }

  const T& value() const& { return std::get<T>(data_); }
  T& value() & { return std::get<T>(data_); }
  T&& value() && { return std::get<T>(std::move(data_)); }

  const Status& status() const { return std::get<Status>(data_); }

 private:
  std::variant<T, Status> data_;
};

}  // namespace aether
