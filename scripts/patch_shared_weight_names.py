#!/usr/bin/env python3
"""Give identical large static weights stable QNN tensor names.

QNN HTP weight sharing (QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED)
matches weights of graphs living in the same context.  The stock LiteRT
tensor pool names every static tensor after its per-graph creation index, so
the decode graph never matches the prefill graph even when it references the
exact same model weights.  This patch (enabled with
F6_NPU_SHARED_WEIGHT_NAMES=1) names large static tensors after a sampled
content hash plus a per-graph occurrence counter, so identical weights get the
same name in both graphs and QNN can share them.
"""

import sys

PATH = "litert-src/litert/vendors/qualcomm/core/tensor_pool.cc"

OLD_INCLUDE = """#include <cstdint>
#include <functional>
"""
NEW_INCLUDE = """#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
"""

OLD_FUNC = """TensorWrapper& TensorPool::CreateStaticTensorWithSuffix(
    Qnn_DataType_t data_type, const QuantizeParamsWrapperVariant& quant_params,
    const std::vector<std::uint32_t>& dimensions, std::string_view suffix,
    std::uint32_t bytes, const void* data, bool copy_data) {
  const auto id = tensor_wrappers_.size();
  auto tensor_name = std::to_string(id) + std::string(suffix);
  return tensor_wrappers_.emplace_back(
      std::move(tensor_name), QNN_TENSOR_TYPE_STATIC, data_type, quant_params,
      dimensions, bytes, data, copy_data);
}
"""

NEW_FUNC = """TensorWrapper& TensorPool::CreateStaticTensorWithSuffix(
    Qnn_DataType_t data_type, const QuantizeParamsWrapperVariant& quant_params,
    const std::vector<std::uint32_t>& dimensions, std::string_view suffix,
    std::uint32_t bytes, const void* data, bool copy_data) {
  const auto id = tensor_wrappers_.size();
  std::string tensor_name;
  const char* shared_env = std::getenv("F6_NPU_SHARED_WEIGHT_NAMES");
  if (shared_env != nullptr && shared_env[0] == '1' && data != nullptr &&
      bytes >= 1024u * 1024u) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t hash = 1469598103934665603ull ^
                         static_cast<std::uint64_t>(bytes);
    auto mix = [&hash](const std::uint8_t* q, std::size_t n) {
      for (std::size_t i = 0; i < n; ++i) {
        hash ^= q[i];
        hash *= 1099511628211ull;
      }
    };
    constexpr std::size_t kChunk = 4096;
    if (bytes <= kChunk * 3) {
      mix(p, bytes);
    } else {
      mix(p, kChunk);
      mix(p + bytes / 2 - kChunk / 2, kChunk);
      mix(p + bytes - kChunk, kChunk);
    }
    char base[64];
    std::snprintf(base, sizeof(base), "f6w_%016llx_%u",
                  static_cast<unsigned long long>(hash), bytes);
    tensor_name = base;
    int occurrence = 0;
    const std::string prefix = tensor_name + "_";
    for (const auto& existing : tensor_wrappers_) {
      const std::string name = existing.GetName();
      if (name == tensor_name ||
          (name.size() > prefix.size() &&
           name.compare(0, prefix.size(), prefix) == 0)) {
        ++occurrence;
      }
    }
    if (occurrence > 0) {
      tensor_name += "_" + std::to_string(occurrence);
    }
  } else {
    tensor_name = std::to_string(id) + std::string(suffix);
  }
  return tensor_wrappers_.emplace_back(
      std::move(tensor_name), QNN_TENSOR_TYPE_STATIC, data_type, quant_params,
      dimensions, bytes, data, copy_data);
}
"""


def main() -> None:
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = PATH
    src = open(path).read()
    if "F6_NPU_SHARED_WEIGHT_NAMES" in src:
        print(f"already patched: {path}")
        return
    assert OLD_INCLUDE in src, "includes anchor not found"
    assert OLD_FUNC in src, "CreateStaticTensorWithSuffix not found"
    src = src.replace(OLD_INCLUDE, NEW_INCLUDE, 1)
    src = src.replace(OLD_FUNC, NEW_FUNC, 1)
    open(path, "w").write(src)
    print(f"patched: {path}")


if __name__ == "__main__":
    main()
