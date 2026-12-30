#!/usr/bin/env python3
"""Keep FLOAT_32 elementwise ops out of QNN 2.53's broken TCM migration.

On Hexagon V73 with QAIRT 2.53, graph prepare's TCM migration pass treats
several FLOAT_32 elementwise ops as TCM-capable and inserts
q::flat_from_vtcm after them, but the op itself stays on PlainFloat.  The
inserted flat_from_vtcm then fails to construct (`No constructible op for
q::flat_from_vtcm`, graph prepare 0x3ea).  Reproduced with a standalone QNN
probe on V73 for ElementWiseSubtract, Divide, Minimum, Maximum, Power, Exp,
Log, SquareRoot and Round; Add, Mul, Neg, Abs, Sin, Cos, Rsqrt, Ceil, Floor,
Sign, Sigmoid, Tanh and SquaredDifference are fine.

Two workarounds are applied at the compiler-plugin builder level, only for
plain FLOAT_32 tensors (other dtypes and quantized tensors keep the original
builder path):

* Subtract: lower to Add(x, Neg(y)) (exact, and Add runs in TCM correctly).
* Divide, Minimum, Maximum, Power, Exp, Log, SquareRoot, Round: run the op in
  FLOAT_16 between two Cast ops (Cast F32->F16, op, Cast F16->F32).  The same
  ops finalize with status 0 in F16 on V73.

This avoids the broken F32 TCM kernels without falling back to CPU and keeps
the graph in a single QNN partition.
"""

import sys

INCLUDE_OLD = '#include "litert/vendors/qualcomm/core/builders/elementwise_op_builder.h"'
INCLUDE_NEW = (
    '#include "litert/vendors/qualcomm/core/builders/elementwise_op_builder.h"\n'
    '#include "litert/vendors/qualcomm/core/builders/cast_op_builder.h"'
)

HELPER = r'''namespace {

bool IsPlainFloat32(const TensorWrapper& tensor) {
  return tensor.GetDataType() == QNN_DATATYPE_FLOAT_32 && !tensor.IsQuant();
}

bool AllPlainFloat32(const std::vector<TensorWrapperRef>& inputs,
                     const std::vector<TensorWrapperRef>& outputs) {
  if (outputs.size() != 1 || inputs.empty()) return false;
  if (!IsPlainFloat32(outputs[0].get())) return false;
  for (const auto& input : inputs) {
    if (!IsPlainFloat32(input.get())) return false;
  }
  return true;
}

// QNN 2.53 V73 TCM migration breaks several FLOAT_32 elementwise ops
// (flat_from_vtcm is inserted after a PlainFloat producer and fails graph
// prepare).  The same ops work in FLOAT_16, so run them in an F16 island.
std::vector<OpWrapper> BuildF32ElementwiseViaF16Island(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, const char* op_type) {
  std::vector<OpWrapper> res;
  std::vector<TensorWrapperRef> inputs_f16;
  inputs_f16.reserve(inputs.size());
  for (const auto& input_ref : inputs) {
    const TensorWrapper& input = input_ref.get();
    TensorWrapper& input_f16 = tensor_pool.CreateNativeTensor(
        QNN_DATATYPE_FLOAT_16, QuantizeParamsWrapperVariant{},
        input.GetDimensions());
    inputs_f16.emplace_back(input_f16);
    res.emplace_back(CreateCastOp(input, input_f16));
  }
  const TensorWrapper& output = outputs[0].get();
  TensorWrapper& output_f16 = tensor_pool.CreateNativeTensor(
      QNN_DATATYPE_FLOAT_16, QuantizeParamsWrapperVariant{},
      output.GetDimensions());
  {
    OpWrapper& op = CreateOpWrapper(res, op_type);
    for (const auto& input : inputs_f16) {
      op.AddInputTensor(input);
    }
    op.AddOutputTensor(output_f16);
  }
  res.emplace_back(CreateCastOp(output_f16, output));
  return res;
}

}  // namespace

'''

SUBS = {
    "BuildElementwiseSubOp": r'''std::vector<OpWrapper> BuildElementwiseSubOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  std::vector<OpWrapper> res;
  if (inputs.size() == 2 && AllPlainFloat32(inputs, outputs)) {
    const TensorWrapper& lhs = inputs[0].get();
    const TensorWrapper& rhs = inputs[1].get();
    TensorWrapper& neg_rhs = tensor_pool.CreateNativeTensor(
        QNN_DATATYPE_FLOAT_32, QuantizeParamsWrapperVariant{},
        rhs.GetDimensions());
    {
      OpWrapper& neg = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_NEG);
      neg.AddInputTensor(rhs);
      neg.AddOutputTensor(neg_rhs);
    }
    // Add is commutative.  Keep the lower-rank operand first so scalar
    // broadcasts do not sit in the second (rejected) operand position.
    if (lhs.GetRank() <= rhs.GetRank()) {
      res.emplace_back(CreateElementWiseAddOp(lhs, neg_rhs, outputs[0].get()));
    } else {
      res.emplace_back(CreateElementWiseAddOp(neg_rhs, lhs, outputs[0].get()));
    }
    return res;
  }
  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_SUBTRACT);
  for (const auto& input : inputs) {
    elementwise_op.AddInputTensor(input);
  }
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwiseDivOp": r'''std::vector<OpWrapper> BuildElementwiseDivOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_DIVIDE);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_DIVIDE);
  for (const auto& input : inputs) {
    elementwise_op.AddInputTensor(input);
  }
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwiseSqrtOp": r'''std::vector<OpWrapper> BuildElementwiseSqrtOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (inputs.size() == 1 && AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_SQUARE_ROOT);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_SQUARE_ROOT);
  elementwise_op.AddInputTensor(inputs[0]);
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwiseMinimumOp": r'''std::vector<OpWrapper> BuildElementwiseMinimumOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_MINIMUM);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_MINIMUM);
  for (const auto& input : inputs) {
    elementwise_op.AddInputTensor(input);
  }
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwiseMaximumOp": r'''std::vector<OpWrapper> BuildElementwiseMaximumOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_MAXIMUM);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_MAXIMUM);
  for (const auto& input : inputs) {
    elementwise_op.AddInputTensor(input);
  }
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwisePowerOp": r'''std::vector<OpWrapper> BuildElementwisePowerOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_POWER);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_POWER);
  for (const auto& input : inputs) {
    elementwise_op.AddInputTensor(input);
  }
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwiseExpOp": r'''std::vector<OpWrapper> BuildElementwiseExpOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (inputs.size() == 1 && AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_EXP);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_EXP);
  elementwise_op.AddInputTensor(inputs[0]);
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwiseLogOp": r'''std::vector<OpWrapper> BuildElementwiseLogOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (inputs.size() == 1 && AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_LOG);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_LOG);
  elementwise_op.AddInputTensor(inputs[0]);
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
    "BuildElementwiseRoundOp": r'''std::vector<OpWrapper> BuildElementwiseRoundOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  if (inputs.size() == 1 && AllPlainFloat32(inputs, outputs)) {
    return BuildF32ElementwiseViaF16Island(
        tensor_pool, inputs, outputs, QNN_OP_ELEMENT_WISE_ROUND);
  }
  std::vector<OpWrapper> res;

  auto& elementwise_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_ROUND);
  elementwise_op.AddInputTensor(inputs[0]);
  elementwise_op.AddOutputTensor(outputs[0]);

  return res;
}
''',
}


def matching_function_end(text, start):
    brace = text.find("{", start)
    if brace < 0:
        raise SystemExit("function body not found")
    depth = 0
    for i in range(brace, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                if text[end:end + 1] == "\n":
                    end += 1
                return end
    raise SystemExit("unbalanced braces")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <elementwise_op_builder.cc>")
    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if "BuildF32ElementwiseViaF16Island" in text:
        print(f"{path}: already patched")
        return
    if INCLUDE_OLD not in text:
        raise SystemExit(f"{path}: elementwise header include not found")
    text = text.replace(INCLUDE_OLD, INCLUDE_NEW, 1)

    anchor = "namespace qnn {\n"
    if anchor not in text:
        raise SystemExit(f"{path}: namespace qnn not found")
    text = text.replace(anchor, anchor + "\n" + HELPER, 1)

    for name, new in SUBS.items():
        marker = "std::vector<OpWrapper> " + name + "("
        pos = text.find(marker)
        if pos < 0:
            raise SystemExit(f"{path}: {name} not found")
        end = matching_function_end(text, pos)
        old = text[pos:end]
        if old.endswith("\n\n"):
            old = old[:-1]
        # Keep one trailing newline after replacement.
        if old.count(name) != 1:
            raise SystemExit(f"{path}: unexpected {name} match")
        text = text[:pos] + new + text[end:]

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"{path}: patched FLOAT_32 elementwise workarounds")


if __name__ == "__main__":
    main()
