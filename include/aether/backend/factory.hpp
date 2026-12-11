#pragma once

#include <memory>
#include <string>
#include <vector>

#include "aether/backend/device.hpp"
#include "aether/core/status.hpp"

namespace aether {

struct ProbedDevice {
  DeviceInfo info;
  int device_index = 0;
  bool available = false;
  std::string backend_name;
  std::string status_note;
};

const char* device_type_name(DeviceType type);
std::vector<ProbedDevice> enumerate_devices();
Result<std::unique_ptr<Backend>> create_backend(DeviceType type, int device_index = 0,
                                                size_t cpu_threads = 0);

}  // namespace aether
