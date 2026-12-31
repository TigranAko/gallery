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
    ):
        assert old in src, f"{name} not found"
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print(f"patched: {path}")


if __name__ == "__main__":
    main()
