#!/usr/bin/env python3
"""Patch LiteRT's QNN graph composer to commute Transpose past Concat.

On Hexagon V73, graph prepare tiles a large Transpose feeding from a Concat.
The tiler can place one tiled inner Concat in TCM (PlainFloat_TCM) and another
in DDR (PlainFloat), leaving the outer q::Concat with mixed memory types.  The
prepare op registry then rejects it with "Selecting disabled op ... q::Concat"
and finalize fails with 0x3ea (seen on Qwen3-1.7B).

Transpose(Concat(axis=a, X_i)) is mathematically identical to
Concat(axis=perm[a], Transpose(X_i)), so rewrite that pattern before emitting
the QNN graph.  This keeps prepare from creating the mixed-placement tiled
Concat while preserving exact semantics.
"""

import sys

MARKER = "CommuteTransposeOverConcat"

HELPER = r"""
// Rewrite Transpose(Concat(axis=a, X_i)) to
// Concat(axis=perm[a], Transpose(X_i)) so Hexagon V73 graph prepare does not
// tile a Transpose around a Concat and end up with mixed PlainFloat /
// PlainFloat_TCM inputs to an internal q::Concat (prepare failure 0x3ea).
void CommuteTransposeOverConcat(std::vector<::qnn::OpWrapper>& ops,
                                ::qnn::TensorPool& tensor_pool) {
  auto is_concat = [](const ::qnn::OpWrapper& op) {
    return op.IsOpCode(::qnn::QnnOpCode::kConcat);
  };
  auto is_transpose = [](const ::qnn::OpWrapper& op) {
    return op.IsOpCode(::qnn::QnnOpCode::kTranspose);
  };

  for (bool changed = true; changed;) {
    changed = false;
    for (std::size_t concat_idx = 0; concat_idx < ops.size(); ++concat_idx) {
      ::qnn::OpWrapper& concat = ops[concat_idx];
      if (!is_concat(concat)) {
        continue;
      }
      const Qnn_OpConfig_t concat_config = concat.GetOpConfig();
      if (concat.GetInputCount() < 2 ||
          concat_config.v1.numOfInputs < 2 ||
          concat_config.v1.numOfOutputs != 1) {
        continue;
      }
      const ::qnn::TensorWrapper& concat_out = concat.GetOutputTensor(0);
      if (concat_out.IsSubgraphOutput() || concat_out.IsQuant()) {
        continue;
      }

      // Only rewrite when the concat output has a single consumer, which must
      // be a Transpose.
      std::size_t transpose_idx = ops.size();
      std::size_t consumer_count = 0;
      for (std::size_t oi = 0; oi < ops.size(); ++oi) {
        const ::qnn::OpWrapper& consumer = ops[oi];
        for (std::size_t ii = 0; ii < consumer.GetInputCount(); ++ii) {
          if (&consumer.GetInputTensor(ii) != &concat_out) {
            continue;
          }
          ++consumer_count;
          if (is_transpose(consumer)) {
            transpose_idx = oi;
          }
        }
      }
      if (consumer_count != 1 || transpose_idx <= concat_idx ||
          transpose_idx >= ops.size()) {
        continue;
      }

      ::qnn::OpWrapper& transpose = ops[transpose_idx];
      const Qnn_OpConfig_t transpose_config = transpose.GetOpConfig();
      if (transpose.GetInputCount() != 1 ||
          transpose_config.v1.numOfInputs != 1 ||
          transpose_config.v1.numOfOutputs != 1) {
        continue;
      }
      if (transpose_config.v1.numOfParams != 1 ||
          transpose_config.v1.params[0].paramType != QNN_PARAMTYPE_TENSOR) {
        continue;
      }
      const ::qnn::TensorWrapper& perm_tensor =
          transpose.GetTensorParam(0).GetTensor();
      if (!perm_tensor.IsTensorStatic() || perm_tensor.IsQuant()) {
        continue;
      }
      const auto perm_data_type = perm_tensor.GetDataType();
      std::vector<std::uint32_t> perm;
      if (perm_data_type == QNN_DATATYPE_UINT_32) {
        const auto data = perm_tensor.GetTensorData<std::uint32_t>();
        if (!data.has_value()) continue;
        perm.assign(data->begin(), data->end());
      } else if (perm_data_type == QNN_DATATYPE_INT_32) {
        const auto data = perm_tensor.GetTensorData<std::int32_t>();
        if (!data.has_value()) continue;
        perm.reserve(data->size());
        for (const std::int32_t v : *data) {
          if (v < 0) {
            perm.clear();
            break;
          }
          perm.push_back(static_cast<std::uint32_t>(v));
        }
      } else {
        continue;
      }

      const std::size_t rank = concat_out.GetDimensions().size();
      if (rank == 0 || perm.size() != rank) {
        continue;
      }
      std::vector<bool> seen(rank, false);
      bool valid_perm = true;
      for (const std::uint32_t p : perm) {
        if (p >= rank || seen[p]) {
          valid_perm = false;
          break;
        }
        seen[p] = true;
      }
      if (!valid_perm) {
        continue;
      }
      // Transpose perm p maps output dim j to input dim p[j], so a Concat
      // axis a in input space becomes axis inverse_perm[a] in output space.
      std::vector<std::uint32_t> inverse_perm(rank, 0);
      for (std::size_t j = 0; j < rank; ++j) {
        inverse_perm[perm[j]] = static_cast<std::uint32_t>(j);
      }
      const ::qnn::TensorWrapper* op_perm = &perm_tensor;
      if (perm_data_type != QNN_DATATYPE_UINT_32) {
        op_perm = &tensor_pool.CloneStaticTensorFrom(
            perm_tensor, QNN_DATATYPE_UINT_32);
      }

      Qnn_Param_t axis_param;
      const auto axis_scalar = concat.GetScalarParam(0);
      if (!axis_scalar.has_value()) {
        continue;
      }
      axis_scalar->CloneTo(axis_param);
      if (axis_param.paramType != QNN_PARAMTYPE_SCALAR) {
        continue;
      }
      std::uint32_t axis = 0;
      if (axis_param.scalarParam.dataType == QNN_DATATYPE_UINT_32) {
        axis = axis_param.scalarParam.uint32Value;
      } else if (axis_param.scalarParam.dataType == QNN_DATATYPE_INT_32) {
        const std::int32_t signed_axis = axis_param.scalarParam.int32Value;
        if (signed_axis < 0) {
          continue;
        }
        axis = static_cast<std::uint32_t>(signed_axis);
      } else {
        continue;
      }
      if (axis >= rank) {
        continue;
      }

      const auto& concat_out_dims = concat_out.GetDimensions();
      std::vector<std::uint32_t> axis_sum(1, 0);
      bool shapes_ok = true;
      for (std::size_t ii = 0; ii < concat.GetInputCount(); ++ii) {
        const ::qnn::TensorWrapper& input = concat.GetInputTensor(ii);
        if (input.IsQuant() ||
            input.GetDataType() != concat_out.GetDataType() ||
            input.GetDimensions().size() != rank) {
          shapes_ok = false;
          break;
        }
        const auto& input_dims = input.GetDimensions();
        for (std::size_t j = 0; j < rank; ++j) {
          if (j == axis) {
            axis_sum[0] += input_dims[j];
          } else if (input_dims[j] != concat_out_dims[j]) {
            shapes_ok = false;
          }
        }
        if (!shapes_ok) break;
      }
      if (!shapes_ok || axis_sum[0] != concat_out_dims[axis]) {
        continue;
      }

      const ::qnn::TensorWrapper& transpose_out =
          transpose.GetOutputTensor(0);
      if (transpose_out.GetDataType() != concat_out.GetDataType() ||
          transpose_out.GetDimensions().size() != rank) {
        continue;
      }
      const auto& transpose_out_dims = transpose_out.GetDimensions();
      bool transpose_shape_ok = true;
      for (std::size_t j = 0; j < rank; ++j) {
        if (transpose_out_dims[j] != concat_out_dims[perm[j]]) {
          transpose_shape_ok = false;
          break;
        }
      }
      if (!transpose_shape_ok) {
        continue;
      }

      std::vector<::qnn::OpWrapper> replacement;
      replacement.reserve(concat.GetInputCount() + 1);
      std::vector<::qnn::ConstTensorWrapperRef> transposed_inputs;
      transposed_inputs.reserve(concat.GetInputCount());
      for (std::size_t ii = 0; ii < concat.GetInputCount(); ++ii) {
        const ::qnn::TensorWrapper& input = concat.GetInputTensor(ii);
        const auto& input_dims = input.GetDimensions();
        std::vector<std::uint32_t> transposed_dims(rank);
        for (std::size_t j = 0; j < rank; ++j) {
          transposed_dims[j] = input_dims[perm[j]];
        }
        ::qnn::TensorWrapper& transposed_input =
            tensor_pool.CloneNativeTensorFrom(input, transposed_dims);
        transposed_inputs.emplace_back(std::cref(transposed_input));
        replacement.emplace_back(
            ::qnn::CreateTransposeOp(input, transposed_input, *op_perm));
      }
      const std::uint32_t new_axis = inverse_perm[axis];
      replacement.emplace_back(::qnn::CreateConcatenationOp(
          transposed_inputs, transpose_out, new_axis));

      LITERT_LOG(LITERT_INFO,
                 "CommuteTransposeOverConcat: rewrote '%s' + '%s' (%zu "
                 "inputs, rank %zu, concat axis %u -> %u)",
                 std::string(concat.GetName()).c_str(),
                 std::string(transpose.GetName()).c_str(),
                 transposed_inputs.size(), rank, axis, new_axis);

      std::vector<::qnn::OpWrapper> rebuilt;
      rebuilt.reserve(ops.size() - 2 + replacement.size());
      for (std::size_t oi = 0; oi < ops.size(); ++oi) {
        if (oi == concat_idx) {
          for (auto& new_op : replacement) {
            rebuilt.emplace_back(std::move(new_op));
          }
        } else if (oi == transpose_idx) {
          continue;
        } else {
          rebuilt.emplace_back(std::move(ops[oi]));
        }
      }
      ops = std::move(rebuilt);
      changed = true;
      break;
    }
  }
}

// Replace a Concat whose inputs are all the same tensor by a broadcasting
// ElementWiseAdd with a zero tensor.  When the input extent along the concat
// axis is 1 and the output extent equals the number of inputs, the concatenated
// output is exactly a broadcast of that tensor along the axis.  On V73 the
// graph tiler splits large mask Concat ops into TCM/DDR tiles and prepare
// rejects the outer q::Concat when those tiles mix memory types (0x3ea); a
// broadcast add over a tiny static zero avoids the tiled Concat entirely.
void LowerDuplicateConcat(std::vector<::qnn::OpWrapper>& ops,
                          ::qnn::TensorPool& tensor_pool) {
  for (std::size_t i = 0; i < ops.size(); ++i) {
    ::qnn::OpWrapper& op = ops[i];
    if (!op.IsOpCode(::qnn::QnnOpCode::kConcat)) {
      continue;
    }
    const std::size_t input_count = op.GetInputCount();
    if (input_count < 2) {
      continue;
    }
    const Qnn_OpConfig_t op_config = op.GetOpConfig();
    if (op_config.v1.numOfOutputs != 1) {
      continue;
    }
    const ::qnn::TensorWrapper& input = op.GetInputTensor(0);
    bool all_same = true;
    for (std::size_t j = 1; j < input_count; ++j) {
      if (&op.GetInputTensor(j) != &input) {
        all_same = false;
        break;
      }
    }
    if (!all_same || !input.IsF32() || input.IsQuant()) {
      continue;
    }
    const ::qnn::TensorWrapper& output = op.GetOutputTensor(0);
    if (!output.IsF32() || output.IsQuant()) {
      continue;
    }
    const auto& in_dims = input.GetDimensions();
    const auto& out_dims = output.GetDimensions();
    if (in_dims.empty() || in_dims.size() != out_dims.size()) {
      continue;
    }
    const auto axis_scalar = op.GetScalarParam(0);
    if (!axis_scalar.has_value()) {
      continue;
    }
    Qnn_Param_t axis_param;
    axis_scalar->CloneTo(axis_param);
    if (axis_param.paramType != QNN_PARAMTYPE_SCALAR) {
      continue;
    }
    std::uint32_t axis = 0;
    if (axis_param.scalarParam.dataType == QNN_DATATYPE_UINT_32) {
      axis = axis_param.scalarParam.uint32Value;
    } else if (axis_param.scalarParam.dataType == QNN_DATATYPE_INT_32) {
      const std::int32_t signed_axis = axis_param.scalarParam.int32Value;
      if (signed_axis < 0) {
        continue;
      }
      axis = static_cast<std::uint32_t>(signed_axis);
    } else {
      continue;
    }
    const std::size_t rank = in_dims.size();
    if (axis >= rank || in_dims[axis] != 1 ||
        out_dims[axis] != input_count) {
      continue;
    }
    bool dims_ok = true;
    for (std::size_t d = 0; d < rank; ++d) {
      if (d != axis && in_dims[d] != out_dims[d]) {
        dims_ok = false;
        break;
      }
    }
    if (!dims_ok) {
      continue;
    }
    std::vector<std::uint32_t> static_dims(rank, 1);
    static_dims[axis] = out_dims[axis];
    ::qnn::TensorWrapper* zero = tensor_pool.CreateStaticTensorWithValue(
        input.GetDataType(), input.GetQuantParams(), static_dims, 0.0f);
    if (zero == nullptr) {
      continue;
    }
    ::qnn::OpWrapper add_op =
        ::qnn::CreateElementWiseAddOp(input, *zero, output);
    LITERT_LOG(LITERT_INFO,
               "LowerDuplicateConcat: rewrote '%s' (%zu identical inputs, "
               "axis %u) to broadcast ElementWiseAdd",
               std::string(op.GetName()).c_str(), input_count, axis);
    ops[i] = std::move(add_op);
  }
}


// Lower remaining F32 Concat ops on the last axis to constant-zero PadV2
// plus ElementWiseAdd.  The V73 central tiler splits large Concat ops into
// tiles and may place some tiled inner Concat outputs in TCM
// (PlainFloat_TCM) and others in DDR (PlainFloat); prepare then rejects the
// outer q::Concat with 0x3ea.  Placing each equal-sized input into its own
// zero-filled slice of the full output shape with Pad and summing the slices
// avoids both Concat and the Reshape/broadcast-mask chain whose tiled
// Reshape/tcm_migration placement also fails with 0x3ea.  Only unquantized
// F32 last-axis Concat with equal input extents is handled; other types and
// layouts keep the original Concat.
void LowerConcatToPadAdd(std::vector<::qnn::OpWrapper>& ops,
                         ::qnn::TensorPool& tensor_pool) {
  for (std::size_t i = 0; i < ops.size(); ++i) {
    ::qnn::OpWrapper& op = ops[i];
    if (!op.IsOpCode(::qnn::QnnOpCode::kConcat)) {
      continue;
    }
    const std::size_t input_count = op.GetInputCount();
    if (input_count < 2) {
      continue;
    }
    const Qnn_OpConfig_t op_config = op.GetOpConfig();
    if (op_config.v1.numOfOutputs != 1) {
      continue;
    }
    const ::qnn::TensorWrapper& output = op.GetOutputTensor(0);
    if (!output.IsF32() || output.IsQuant()) {
      continue;
    }
    const auto& out_dims = output.GetDimensions();
    const std::size_t rank = out_dims.size();
    if (rank == 0) {
      continue;
    }
    const auto axis_scalar = op.GetScalarParam(0);
    if (!axis_scalar.has_value()) {
      continue;
    }
    Qnn_Param_t axis_param;
    axis_scalar->CloneTo(axis_param);
    if (axis_param.paramType != QNN_PARAMTYPE_SCALAR) {
      continue;
    }
    std::uint32_t axis = 0;
    if (axis_param.scalarParam.dataType == QNN_DATATYPE_UINT_32) {
      axis = axis_param.scalarParam.uint32Value;
    } else if (axis_param.scalarParam.dataType == QNN_DATATYPE_INT_32) {
      const std::int32_t signed_axis = axis_param.scalarParam.int32Value;
      if (signed_axis < 0) {
        continue;
      }
      axis = static_cast<std::uint32_t>(signed_axis);
    } else {
      continue;
    }
    if (axis + 1 != rank) {
      continue;
    }
    bool shapes_ok = true;
    std::uint32_t axis_extent = 0;
    for (std::size_t k = 0; k < input_count; ++k) {
      const ::qnn::TensorWrapper& input = op.GetInputTensor(k);
      if (!input.IsF32() || input.IsQuant()) {
        shapes_ok = false;
        break;
      }
      const auto& in_dims = input.GetDimensions();
      if (in_dims.size() != rank || in_dims[axis] == 0) {
        shapes_ok = false;
        break;
      }
      if (k == 0) {
        axis_extent = in_dims[axis];
      } else if (in_dims[axis] != axis_extent) {
        shapes_ok = false;
        break;
      }
      for (std::size_t d = 0; d < rank; ++d) {
        if (d != axis && in_dims[d] != out_dims[d]) {
          shapes_ok = false;
          break;
        }
      }
      if (!shapes_ok) {
        break;
      }
    }
    if (!shapes_ok ||
        static_cast<std::uint64_t>(axis_extent) * input_count !=
            out_dims[axis]) {
      continue;
    }

    std::vector<::qnn::OpWrapper> replacement;
    std::vector<const ::qnn::TensorWrapper*> padded_tensors;
    replacement.reserve(input_count * 2);
    padded_tensors.reserve(input_count);
    for (std::size_t k = 0; k < input_count; ++k) {
      const ::qnn::TensorWrapper& input = op.GetInputTensor(k);
      std::vector<std::uint32_t> pad_data;
      pad_data.reserve(rank * 2);
      for (std::size_t d = 0; d < rank; ++d) {
        if (d == axis) {
          pad_data.push_back(
              static_cast<std::uint32_t>(k * axis_extent));
          pad_data.push_back(
              static_cast<std::uint32_t>((input_count - 1 - k) * axis_extent));
        } else {
          pad_data.push_back(0u);
          pad_data.push_back(0u);
        }
      }
      const std::vector<std::uint32_t> pad_dims = {
          static_cast<std::uint32_t>(rank), 2u};
      ::qnn::TensorWrapper& pad_tensor = tensor_pool.CreateStaticTensor(
          QNN_DATATYPE_UINT_32, input.GetQuantParams(), pad_dims,
          static_cast<std::uint32_t>(pad_data.size() * sizeof(std::uint32_t)),
          pad_data.data());
      ::qnn::TensorWrapper& padded =
          tensor_pool.CloneNativeTensorFrom(input, out_dims);
      ::qnn::OpWrapper pad_op(::qnn::GetUniqueOpName(QNN_OP_PAD),
                              QNN_OP_PAD, ::qnn::QnnOpCode::kPad);
      pad_op.AddInputTensor(input);
      pad_op.AddOutputTensor(padded);
      pad_op.AddScalarParam<std::uint32_t>(
          QNN_OP_PAD_PARAM_SCHEME,
          static_cast<std::uint32_t>(QNN_OP_PAD_SCHEME_CONSTANT));
      pad_op.AddTensorParam(QNN_OP_PAD_PARAM_PAD_AMOUNT, pad_tensor);
      pad_op.AddScalarParam<float>(QNN_OP_PAD_PARAM_PAD_CONSTANT_VALUE, 0.0f);
      replacement.emplace_back(std::move(pad_op));
      padded_tensors.push_back(&padded);
    }
    const ::qnn::TensorWrapper& concat_output = op.GetOutputTensor(0);
    const ::qnn::TensorWrapper* acc = padded_tensors[0];
    for (std::size_t k = 1; k < padded_tensors.size(); ++k) {
      if (k + 1 == padded_tensors.size()) {
        replacement.emplace_back(::qnn::CreateElementWiseAddOp(
            *acc, *padded_tensors[k], concat_output));
      } else {
        ::qnn::TensorWrapper& sum =
            tensor_pool.CloneNativeTensorFrom(*acc, out_dims);
        replacement.emplace_back(::qnn::CreateElementWiseAddOp(
            *acc, *padded_tensors[k], sum));
        acc = &sum;
      }
    }
    LITERT_LOG(LITERT_INFO,
               "LowerConcatToPadAdd: rewrote '%s' (%zu inputs, rank %zu, "
               "axis %u) to Pad + Add",
               std::string(op.GetName()).c_str(), input_count, rank, axis);
    std::vector<::qnn::OpWrapper> rebuilt;
    rebuilt.reserve(ops.size() - 1 + replacement.size());
    for (std::size_t oi = 0; oi < ops.size(); ++oi) {
      if (oi == i) {
        for (auto& new_op : replacement) {
          rebuilt.emplace_back(std::move(new_op));
        }
      } else {
        rebuilt.emplace_back(std::move(ops[oi]));
      }
    }
    ops = std::move(rebuilt);
    i = i + replacement.size() - 1;
  }
}
"""

ANCHOR_HELPER = """LiteRtStatus MapGraph(const LiteRtCompilerContext* ctx, QnnManager& qnn,"""

ANCHOR_CALL = """  const ::qnn::G2GConfig g2g_option = ::qnn::G2GConfig::kMHAOptPrefill;
  GraphToGraphTransform(g2g_option, graph_op_wrappers, tensor_pool,
                        [&qnn, &qnn_backend](::qnn::OpWrapper& op) -> bool {
                          return qnn.ValidateOp(qnn_backend, op) ==
                                 kLiteRtStatusOk;
                        });
"""

NEW_CALL = ANCHOR_CALL + """  LowerDuplicateConcat(graph_op_wrappers, tensor_pool);
  LowerConcatToPadAdd(graph_op_wrappers, tensor_pool);
  CommuteTransposeOverConcat(graph_op_wrappers, tensor_pool);
"""


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <qnn_compose_graph.cc>")
    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if MARKER in text:
        print(f"{path}: already patched")
        return
    if text.count(ANCHOR_HELPER) != 1:
        raise SystemExit(f"{path}: MapGraph anchor not found exactly once")
    if text.count(ANCHOR_CALL) != 1:
        raise SystemExit(f"{path}: GraphToGraphTransform anchor not found exactly once")
    text = text.replace(ANCHOR_HELPER, HELPER + "\n" + ANCHOR_HELPER, 1)
    text = text.replace(ANCHOR_CALL, NEW_CALL, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"{path}: patched CommuteTransposeOverConcat")


if __name__ == "__main__":
    main()
