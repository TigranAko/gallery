#!/usr/bin/env python3
"""Split QNN compilation into weight-budgeted NPU partitions.

On Hexagon V73 the backend is effectively limited to one NPU session (~2.6 GB)
and HyperOS limits the app process (~3.5 GB).  Compiling or running the whole
Qwen3.5-2B int8 graph copies ~1.9 GB of weights into QNN on top of the mapped
model, peaking at ~4.8 GB RSS and getting the process (and all other apps)
killed.

This patch changes the QNN compiler plugin in two ways:

1. During partitioning, once the constant weights selected for the current NPU
   partition would exceed the budget, start a new partition instead of leaving
   the rest of the graph on CPU.  QNN-supported ops therefore all stay on NPU;
   only ops the plugin does not support remain on CPU.
2. During compilation, serialize and free each QNN context immediately after
   its graph is composed (when not using JIT handles or weight sharing) instead
   of keeping every context alive until the end of the compile.  This bounds
   the compile-time peak to roughly one partition at a time.

Optional experiment switches (all off by default):
- F6_NPU_FORCE_JIT=1: compile without serializing context binaries.
- F6_NPU_FORCE_WEIGHT_SHARING=1: reuse one QNN context for subgraphs that
  reference the same weights.
- F6_NPU_SHARE_BY_CONTENT=1: match shared weights by sampled content hash
  instead of buffer id (prefill/decode use different external buffer ids for
  the same file offsets).
- F6_NPU_FORCE_HTP_WEIGHT_SHARING=1: also request QNN HTP weight sharing on
  device (upstream enables the config only on x86-64 hosts).
- F6_NPU_EVICT_WEIGHTS=1: after each partition is finalized, drop the
  file-backed model weight pages from the process RSS with MADV_DONTNEED.
  QNN copies the weights into its context during graph finalize, so the
  mapping only causes avoidable RSS peaks (1.3+ GB) during compilation.

The default budget is 384 MiB per NPU partition.  For experiments it can be
overridden with F6_NPU_MAX_WEIGHTS_MB; production uses the compiled default.
"""

import sys

PATH = "litert-src/litert/vendors/qualcomm/compiler/qnn_compiler_plugin.cc"

OLD_LOOP = """  const auto ops = graph.Ops();
  for (size_t op_index = 0; op_index < ops.size(); ++op_index) {
    const auto& op = ops[op_index];
    // default constructed, won't add tensor to QNN
"""

NEW_LOOP = """  const auto ops = graph.Ops();
  // Partial NPU offload: split the QNN graph into multiple partitions so each
  // partition stays within the device memory budget.  Every supported op is
  // still selected for NPU; starting a new partition only changes how ops are
  // grouped and compiled.
  size_t selected_weight_bytes = 0;
  size_t weight_budget_bytes = 384ull * 1024ull * 1024ull;
  if (const char* env_budget = std::getenv("F6_NPU_MAX_WEIGHTS_MB")) {
    const long mb = std::strtol(env_budget, nullptr, 10);
    if (mb > 0) {
      weight_budget_bytes =
          static_cast<size_t>(mb) * 1024ull * 1024ull;
    }
  }
  LiteRtParamIndex current_partition_index = kDefaultPartitionIndex;
  bool has_selected_op = false;
  for (size_t op_index = 0; op_index < ops.size(); ++op_index) {
    const auto& op = ops[op_index];
    size_t op_weight_bytes = 0;
    for (const auto& input : op.Inputs()) {
      if (input.HasWeights()) {
        op_weight_bytes += input.Weights().Bytes().size();
      }
    }
    if (op_weight_bytes > weight_budget_bytes) {
      LITERT_LOG(LITERT_INFO,
                 "NPU weight budget %zu bytes: leaving op %zu with %zu "
                 "weight bytes on CPU",
                 weight_budget_bytes, op_index, op_weight_bytes);
      continue;
    }
    if (op_weight_bytes > 0 && has_selected_op &&
        selected_weight_bytes + op_weight_bytes > weight_budget_bytes) {
      LITERT_LOG(LITERT_INFO,
                 "NPU weight budget %zu bytes reached at op %zu; starting "
                 "NPU partition %u",
                 weight_budget_bytes, op_index,
                 static_cast<unsigned>(current_partition_index + 1));
      ++current_partition_index;
      selected_weight_bytes = 0;
      has_selected_op = false;
    }
    // default constructed, won't add tensor to QNN
"""

OLD_PUSH = """      LITERT_RETURN_IF_ERROR(
          // Use default partition index if vendor doesn't support multiple
          // partitions.
          compiler_plugin->ctx()->push_op(selected_ops, op.Get(),
                                          kDefaultPartitionIndex));
"""

NEW_PUSH = """      LITERT_RETURN_IF_ERROR(
          // Group ops into memory-budgeted partitions.
          compiler_plugin->ctx()->push_op(selected_ops, op.Get(),
                                          current_partition_index));
      selected_weight_bytes += op_weight_bytes;
      has_selected_op = true;
"""

OLD_COMPOSE = """    if (!backend_options.GetSchematicDir().empty()) {
      LITERT_RETURN_IF_ERROR(
          MoveSchematic(entry_point_name, backend_options.GetSchematicDir()));
    }

    if (backend_options.GetEnableJustInTime()) {
"""

NEW_COMPOSE = """    if (!backend_options.GetSchematicDir().empty()) {
      LITERT_RETURN_IF_ERROR(
          MoveSchematic(entry_point_name, backend_options.GetSchematicDir()));
    }

    if (!backend_options.GetEnableJustInTime() && !share_contexts &&
        backend_options.GetSaverOutputDir().empty() &&
        backend_options.GetBackendType() != ::qnn::BackendType::kIrBackend) {
      LITERT_LOG(LITERT_INFO,
                 "Generating context binary %u before releasing context",
                 static_cast<unsigned>(context_handle_idx));
      LITERT_RETURN_IF_ERROR(qnn_manager->GenerateContextBinary(
          context_handles[context_handle_idx].Get(),
          result->context_bin[context_handle_idx]));
      LITERT_LOG(LITERT_INFO, "Context binary %u generated",
                 static_cast<unsigned>(context_handle_idx));
      // Drop the QNN context now so the next partition does not accumulate
      // another full copy of its weights in the compiler process.
      context_handles[context_handle_idx] = QnnManager::ContextHandle();
    }

    if (backend_options.GetEnableJustInTime()) {
"""


OLD_OPTIONS = """  auto backend_options = compiler_plugin->Options();
  auto compose_graph_options = compiler_plugin->Options();
"""

NEW_OPTIONS = """  auto backend_options = compiler_plugin->Options();
  auto compose_graph_options = compiler_plugin->Options();
  if (const char* env = std::getenv("F6_NPU_FORCE_JIT")) {
    if (std::string(env) == "1") {
      LITERT_LOG(LITERT_INFO,
                 "F6_NPU_FORCE_JIT: enabling Just-In-Time compilation");
      backend_options.SetEnableJustInTime(true);
    }
  }
  if (const char* env = std::getenv("F6_NPU_FORCE_WEIGHT_SHARING")) {
    if (std::string(env) == "1") {
      LITERT_LOG(LITERT_INFO,
                 "F6_NPU_FORCE_WEIGHT_SHARING: enabling weight sharing");
      backend_options.SetEnableWeightSharing(true);
    }
  }
"""

OLD_WS_SUPPORT = """bool IsWeightSharingSupported() {
#if defined(__x86_64__) || defined(_M_X64)
"""

NEW_WS_SUPPORT = """bool IsWeightSharingSupported() {
  if (const char* env = std::getenv("F6_NPU_FORCE_HTP_WEIGHT_SHARING")) {
    if (std::string(env) == "1") {
      return true;
    }
  }
#if defined(__x86_64__) || defined(_M_X64)
"""

OLD_WS_MAP = """  WeightSharingMap weight_sharing_map;
  LiteRtContextHandleIdx next_context_handle_idx = 0;

  const bool share_contexts = backend_options.GetEnableWeightSharing();
  std::vector<QnnManager::ContextHandle> context_handles;
"""

NEW_WS_MAP = """  WeightSharingMap weight_sharing_map;
  absl::flat_hash_map<uint64_t, LiteRtContextHandleIdx>
      weight_sharing_fingerprint_map;
  bool share_by_content = false;
  if (const char* env = std::getenv("F6_NPU_SHARE_BY_CONTENT")) {
    share_by_content = (std::string(env) == "1");
  }
  auto weight_fingerprint = [](absl::Span<const uint8_t> bytes) {
    const uint8_t* data = bytes.data();
    const size_t size = bytes.size();
    uint64_t hash = 1469598103934665603ull ^ static_cast<uint64_t>(size);
    const size_t sample = size < 128 ? size : 128;
    for (size_t i = 0; i < sample; ++i) {
      hash ^= data[i];
      hash *= 1099511628211ull;
    }
    if (size > sample) {
      for (size_t i = size - sample; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ull;
      }
    }
    return hash;
  };
  LiteRtContextHandleIdx next_context_handle_idx = 0;

  const bool share_contexts = backend_options.GetEnableWeightSharing();
  std::vector<QnnManager::ContextHandle> context_handles;
"""

OLD_WS_LOOKUP = """          if (input.IsConstant()) {
            auto buffer_id = input.Weights().BufferId();
            auto it = weight_sharing_map.find(buffer_id);
            if (it != weight_sharing_map.end()) {
              if (input.Weights().Bytes().size() >= largest_weight_size) {
                context_handle_idx = it->second;
                largest_weight_size = input.Weights().Bytes().size();
              }
            }
          }
"""

NEW_WS_LOOKUP = """          if (input.IsConstant()) {
            const auto bytes = input.Weights().Bytes();
            if (share_by_content) {
              if (bytes.size() >= 1024u * 1024u) {
                const uint64_t fp = weight_fingerprint(bytes);
                auto it = weight_sharing_fingerprint_map.find(fp);
                if (it != weight_sharing_fingerprint_map.end() &&
                    bytes.size() >= largest_weight_size) {
                  context_handle_idx = it->second;
                  largest_weight_size = bytes.size();
                }
              }
            } else {
              auto buffer_id = input.Weights().BufferId();
              auto it = weight_sharing_map.find(buffer_id);
              if (it != weight_sharing_map.end()) {
                if (bytes.size() >= largest_weight_size) {
                  context_handle_idx = it->second;
                  largest_weight_size = bytes.size();
                }
              }
            }
          }
"""

OLD_WS_SET = """        if (input.IsConstant()) {
          auto buffer_id = input.Weights().BufferId();
          weight_sharing_map[buffer_id] = context_handle_idx;
        }
"""

NEW_WS_SET = """        if (input.IsConstant()) {
          auto buffer_id = input.Weights().BufferId();
          if (share_by_content) {
            const auto bytes = input.Weights().Bytes();
            if (bytes.size() >= 1024u * 1024u) {
              weight_sharing_fingerprint_map[weight_fingerprint(bytes)] =
                  context_handle_idx;
            }
          } else {
            weight_sharing_map[buffer_id] = context_handle_idx;
          }
        }
"""

OLD_BYTECODE_INDEX = """    result->byte_code_index[partition_idx] = context_handle_idx;
"""

NEW_BYTECODE_INDEX = """    result->byte_code_index[partition_idx] =
        backend_options.GetEnableJustInTime() ? partition_idx
                                              : context_handle_idx;
"""


OLD_COMPOSE_END = """    if (backend_options.GetEnableJustInTime()) {
      auto jit_graph = std::make_unique<litert::qnn::QnnJitGraph>();
      jit_graph->context_handle = context_handles[context_handle_idx].Get();
      jit_graph->profile_handle =
          context_handles[context_handle_idx].get_profile_handle();
      jit_graph->graph_name = entry_point_name;
      jit_graph->inputs = std::move(inputs);
      jit_graph->outputs = std::move(outputs);
      result->jit_graphs.push_back(std::move(jit_graph));
    }
  }
"""

NEW_COMPOSE_END = """    if (backend_options.GetEnableJustInTime()) {
      auto jit_graph = std::make_unique<litert::qnn::QnnJitGraph>();
      jit_graph->context_handle = context_handles[context_handle_idx].Get();
      jit_graph->profile_handle =
          context_handles[context_handle_idx].get_profile_handle();
      jit_graph->graph_name = entry_point_name;
      jit_graph->inputs = std::move(inputs);
      jit_graph->outputs = std::move(outputs);
      result->jit_graphs.push_back(std::move(jit_graph));
    }
    if (const char* evict_env = std::getenv("F6_NPU_EVICT_WEIGHTS");
        evict_env != nullptr && std::string(evict_env) == "1") {
      F6EvictModelFilePages();
    }
  }
"""

OLD_HELPER_ANCHOR = """::qnn::ContextConfigs BuildCompileContextConfigs(
"""

NEW_HELPER = """void F6EvictModelFilePages() {
  // Drop clean page-cache pages for the model file.  The weights were already
  // copied into QNN during graph finalize; keeping the file mapping resident
  // only inflates RSS while the NEXT partition's weights are read.
  FILE* maps = std::fopen("/proc/self/maps", "r");
  if (maps == nullptr) {
    return;
  }
  char line[4096];
  while (std::fgets(line, sizeof(line), maps) != nullptr) {
    unsigned long start = 0;
    unsigned long end = 0;
    unsigned long offset = 0;
    char perms[8] = {0};
    char path[2048] = {0};
    int n = std::sscanf(line, "%lx-%lx %7s %lx %*s %*s %2047[^\\n]",
                        &start, &end, perms, &offset, path);
    if (n < 5) {
      continue;
    }
    char* p = path;
    while (*p == ' ' || *p == '\\t') {
      ++p;
    }
    if (*p != '/') {
      continue;
    }
    if (std::strstr(p, ".litertlm") == nullptr &&
        std::strstr(p, ".tflite") == nullptr) {
      continue;
    }
    if (end > start) {
      ::madvise(reinterpret_cast<void*>(start), end - start,
                MADV_DONTNEED);
    }
  }
  std::fclose(maps);
}

::qnn::ContextConfigs BuildCompileContextConfigs(
"""

OLD_INCLUDE_ANCHOR = """#include <vector>
"""

NEW_INCLUDE = """#include <vector>

#include <sys/mman.h>

#include <cstdio>
#include <cstring>
"""

OLD_GENERATE = """    result->context_bin.resize(next_context_handle_idx);
    for (int i = 0; i < next_context_handle_idx; ++i) {
      LITERT_LOG(LITERT_INFO, "%s", "Generating context binary");
      LITERT_RETURN_IF_ERROR(qnn_manager->GenerateContextBinary(
          context_handles[i].Get(), result->context_bin[i]));
      LITERT_LOG(LITERT_INFO, "Context binary %d generated", i);
    }
"""

NEW_GENERATE = """    result->context_bin.resize(next_context_handle_idx);
    for (int i = 0; i < next_context_handle_idx; ++i) {
      if (!context_handles[i]) {
        continue;  // Already serialized and released after composing.
      }
      LITERT_LOG(LITERT_INFO, "%s", "Generating context binary");
      LITERT_RETURN_IF_ERROR(qnn_manager->GenerateContextBinary(
          context_handles[i].Get(), result->context_bin[i]));
      LITERT_LOG(LITERT_INFO, "Context binary %d generated", i);
    }
"""


def main() -> None:
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = PATH
    src = open(path).read()
    if "NPU weight budget" in src:
        print(f"already patched: {path}")
        return
    for name, old, new in (
        ("partition loop", OLD_LOOP, NEW_LOOP),
        ("push_op block", OLD_PUSH, NEW_PUSH),
        ("compose block", OLD_COMPOSE, NEW_COMPOSE),
        ("generate block", OLD_GENERATE, NEW_GENERATE),
        ("options override", OLD_OPTIONS, NEW_OPTIONS),
        ("weight sharing support", OLD_WS_SUPPORT, NEW_WS_SUPPORT),
        ("weight sharing map", OLD_WS_MAP, NEW_WS_MAP),
        ("weight sharing lookup", OLD_WS_LOOKUP, NEW_WS_LOOKUP),
        ("weight sharing set", OLD_WS_SET, NEW_WS_SET),
        ("jit bytecode index", OLD_BYTECODE_INDEX, NEW_BYTECODE_INDEX),
        ("compose end evict hook", OLD_COMPOSE_END, NEW_COMPOSE_END),
    ):
        assert old in src, f"{name} not found"
        src = src.replace(old, new, 1)
    for name, old, new in (
        ("include for evict helper", OLD_INCLUDE_ANCHOR, NEW_INCLUDE),
        ("evict helper", OLD_HELPER_ANCHOR, NEW_HELPER),
    ):
        assert old in src, f"{name} not found"
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print(f"patched: {path}")


if __name__ == "__main__":
    main()
