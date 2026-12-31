#!/usr/bin/env python3
"""Cap how much weight data one QNN partition may contain.

On Hexagon V73 the backend is effectively limited to one NPU session (~2.6 GB)
and HyperOS limits the app process (~3.5 GB).  Compiling or running the whole
Qwen3.5-2B int8 graph copies ~1.9 GB of weights into QNN on top of the mapped
model, peaking at ~4.8 GB RSS and getting the process (and all other apps)
killed.  The same happens for larger models.

LiteRT's partitioner already leaves unsupported ops (EmbeddingLookup etc.) on
CPU.  This patch extends the QNN compiler plugin so that, in addition, it stops
selecting ops for NPU once the weight bytes selected for a subgraph would
exceed a budget.  Ops after the budget point stay on the CPU partition, which
gives a contiguous CPU tail (typically the last layers and lm_head) and keeps
both the JIT peak and the runtime HTP session within device memory.

The default budget is 384 MiB per subgraph.  For experiments it can be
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
  // Partial NPU offload: keep the QNN graph within the device memory budget.
  // Once the selected constant weights exceed the budget, leave the remaining
  // ops (contiguous tail: last layers + lm_head) on the CPU partition.
  size_t selected_weight_bytes = 0;
  size_t weight_budget_bytes = 384ull * 1024ull * 1024ull;
  if (const char* env_budget = std::getenv("F6_NPU_MAX_WEIGHTS_MB")) {
    const long mb = std::strtol(env_budget, nullptr, 10);
    if (mb > 0) {
      weight_budget_bytes =
          static_cast<size_t>(mb) * 1024ull * 1024ull;
    }
  }
  for (size_t op_index = 0; op_index < ops.size(); ++op_index) {
    const auto& op = ops[op_index];
    size_t op_weight_bytes = 0;
    for (const auto& input : op.Inputs()) {
      if (input.HasWeights()) {
        op_weight_bytes += input.Weights().Bytes().size();
      }
    }
    if (op_weight_bytes > 0 &&
        selected_weight_bytes + op_weight_bytes > weight_budget_bytes) {
      LITERT_LOG(LITERT_INFO,
                 "NPU weight budget %zu bytes reached at op %zu; leaving %zu "
                 "remaining ops on CPU",
                 weight_budget_bytes, op_index, ops.size() - op_index);
      break;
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
          // Use default partition index if vendor doesn't support multiple
          // partitions.
          compiler_plugin->ctx()->push_op(selected_ops, op.Get(),
                                          kDefaultPartitionIndex));
      selected_weight_bytes += op_weight_bytes;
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
    assert OLD_LOOP in src, "partition loop not found"
    assert OLD_PUSH in src, "push_op block not found"
    src = src.replace(OLD_LOOP, NEW_LOOP, 1)
    src = src.replace(OLD_PUSH, NEW_PUSH, 1)
    open(path, "w").write(src)
    print(f"patched: {path}")


if __name__ == "__main__":
    main()
