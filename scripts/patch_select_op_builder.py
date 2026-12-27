#!/usr/bin/env python3
"""Patch LiteRT's QNN plugin BuildSelectOp to lower Select arithmetically.

QNN HTP turns ElementWiseSelect into the internal q::Select.exe op, which has
no TCM migration properties and makes graph prepare fail on Hexagon V73.
Replacing floating point Select/SelectV2 with ElementWiseNot + Cast + Multiply
+ Add avoids that internal op while keeping exact semantics for finite masks.

On V73 a Cast from a computed BOOL tensor directly into a F32 Multiply gets
rewritten to Dequantize@ff.fB/PlainFloat, which q::flat_from_vtcm cannot
consume during graph prepare (0x3ea).  Passing each cast mask through
ElementWiseSquaredDifference(mask, 0) preserves 0/1 values for finite masks
and keeps the HTP optimizer from fusing the Cast into that unsupported op.
"""

import sys

OLD = """LiteRtStatus BuildSelectOp(const compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers,
                           bool use_htp_preferences) {
  op_wrappers.clear();
  op_wrappers.emplace_back(::qnn::CreateSelectOp(
      input_tensors[0], input_tensors[1], input_tensors[2], output_tensors[0]));
  return kLiteRtStatusOk;
}"""

NEW = """LiteRtStatus BuildSelectOp(const compiler::Op& litert_op,
                           ::qnn::TensorPool& tensor_pool,
                           std::vector<::qnn::TensorWrapperRef>& input_tensors,
                           std::vector<::qnn::TensorWrapperRef>& output_tensors,
                           std::vector<::qnn::OpWrapper>& op_wrappers,
                           bool use_htp_preferences) {
  op_wrappers.clear();
  const ::qnn::TensorWrapper& condition = input_tensors[0].get();
  const ::qnn::TensorWrapper& input_1 = input_tensors[1].get();
  const ::qnn::TensorWrapper& input_2 = input_tensors[2].get();
  const ::qnn::TensorWrapper& output = output_tensors[0].get();
  const Qnn_DataType_t data_type = input_1.GetDataType();
  const bool float_select =
      (data_type == QNN_DATATYPE_FLOAT_16 ||
       data_type == QNN_DATATYPE_FLOAT_32) &&
      input_2.GetDataType() == data_type &&
      output.GetDataType() == data_type &&
      condition.GetDataType() == QNN_DATATYPE_BOOL_8 &&
      !condition.IsQuant() && !input_1.IsQuant() && !input_2.IsQuant() &&
      !output.IsQuant();
  if (!float_select) {
    op_wrappers.emplace_back(::qnn::CreateSelectOp(
        input_tensors[0], input_tensors[1], input_tensors[2],
        output_tensors[0]));
    return kLiteRtStatusOk;
  }

  // QNN HTP lowers ElementWiseSelect to q::Select.exe, which has no TCM
  // migration properties and fails graph prepare on V73.  Lower floating
  // point Select to arithmetic instead:
  //   mask = Cast(condition)
  //   not_mask = Cast(Not(condition))
  //   output = mask * x + not_mask * y
  // Using ElementWiseNot on the BOOL condition avoids ElementWiseSubtract on
  // FLOAT_32 tensors: QNN rewrites that subtract into a Sub@t*3/PlainFloat
  // producer that q::flat_from_vtcm cannot consume on V73 (prepare 0x3ea).
  const std::vector<std::uint32_t> cond_dims = condition.GetDimensions();
  const std::vector<std::uint32_t> x_dims = input_1.GetDimensions();
  const std::vector<std::uint32_t> y_dims = input_2.GetDimensions();

  auto broadcast_dims = [](const std::vector<std::uint32_t>& a,
                           const std::vector<std::uint32_t>& b) {
    const std::size_t rank = std::max(a.size(), b.size());
    std::vector<std::uint32_t> dims(rank, 1);
    for (std::size_t i = 0; i < rank; ++i) {
      const std::uint32_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
      const std::uint32_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
      dims[rank - 1 - i] = std::max(da, db);
    }
    return dims;
  };

  // Static scalar zero used to keep cast BOOL masks out of the unsupported
  // Dequantize@ff.fB/PlainFloat optimizer fusion.
  const std::uint16_t zero_f16 = 0;
  const std::uint32_t zero_f32 = 0;
  const void* zero_data = data_type == QNN_DATATYPE_FLOAT_16
                              ? static_cast<const void*>(&zero_f16)
                              : static_cast<const void*>(&zero_f32);
  const std::uint32_t zero_bytes = data_type == QNN_DATATYPE_FLOAT_16
                                       ? sizeof(zero_f16)
                                       : sizeof(zero_f32);
  ::qnn::TensorWrapper& zero_scalar = tensor_pool.CreateStaticTensor(
      data_type, ::qnn::QuantizeParamsWrapperVariant{}, {1}, zero_bytes,
      zero_data);

  ::qnn::TensorWrapper& mask_fp = tensor_pool.CreateNativeTensor(
      data_type, ::qnn::QuantizeParamsWrapperVariant{}, cond_dims);
  op_wrappers.emplace_back(::qnn::CreateCastOp(condition, mask_fp));

  ::qnn::TensorWrapper& mask_sq = tensor_pool.CreateNativeTensor(
      data_type, ::qnn::QuantizeParamsWrapperVariant{}, cond_dims);
  {
    ::qnn::OpWrapper& sqdiff = ::qnn::CreateOpWrapper(
        op_wrappers, QNN_OP_ELEMENT_WISE_SQUARED_DIFFERENCE);
    sqdiff.AddInputTensor(mask_fp);
    sqdiff.AddInputTensor(zero_scalar);
    sqdiff.AddOutputTensor(mask_sq);
  }

  ::qnn::TensorWrapper& not_condition = tensor_pool.CreateNativeTensor(
      QNN_DATATYPE_BOOL_8, ::qnn::QuantizeParamsWrapperVariant{}, cond_dims);
  op_wrappers.emplace_back(
      ::qnn::CreateElementWiseNotOp(condition, not_condition));

  ::qnn::TensorWrapper& not_mask_fp = tensor_pool.CreateNativeTensor(
      data_type, ::qnn::QuantizeParamsWrapperVariant{}, cond_dims);
  op_wrappers.emplace_back(::qnn::CreateCastOp(not_condition, not_mask_fp));

  ::qnn::TensorWrapper& not_mask_sq = tensor_pool.CreateNativeTensor(
      data_type, ::qnn::QuantizeParamsWrapperVariant{}, cond_dims);
  {
    ::qnn::OpWrapper& sqdiff = ::qnn::CreateOpWrapper(
        op_wrappers, QNN_OP_ELEMENT_WISE_SQUARED_DIFFERENCE);
    sqdiff.AddInputTensor(not_mask_fp);
    sqdiff.AddInputTensor(zero_scalar);
    sqdiff.AddOutputTensor(not_mask_sq);
  }

  // term1 = mask * x
  ::qnn::TensorWrapper& term1 = tensor_pool.CreateNativeTensor(
      data_type, ::qnn::QuantizeParamsWrapperVariant{},
      broadcast_dims(cond_dims, x_dims));
  if (cond_dims.size() <= x_dims.size()) {
    op_wrappers.emplace_back(
        ::qnn::CreateElementWiseMulOp(mask_sq, input_1, term1));
  } else {
    op_wrappers.emplace_back(
        ::qnn::CreateElementWiseMulOp(input_1, mask_sq, term1));
  }

  // term2 = (1 - mask) * y.  Keep the lower-rank (scalar) operand first; the
  // HTP validator rejects a scalar broadcast operand in the second position.
  ::qnn::TensorWrapper& term2 = tensor_pool.CreateNativeTensor(
      data_type, ::qnn::QuantizeParamsWrapperVariant{},
      broadcast_dims(y_dims, cond_dims));
  if (y_dims.size() <= cond_dims.size()) {
    op_wrappers.emplace_back(
        ::qnn::CreateElementWiseMulOp(input_2, not_mask_sq, term2));
  } else {
    op_wrappers.emplace_back(
        ::qnn::CreateElementWiseMulOp(not_mask_sq, input_2, term2));
  }

  op_wrappers.emplace_back(
      ::qnn::CreateElementWiseAddOp(term1, term2, output));
  return kLiteRtStatusOk;
}"""


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <qnn_compose_graph.cc>")
    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if NEW in text:
        print(f"{path}: already patched")
        return
    if OLD not in text:
        raise SystemExit(f"{path}: BuildSelectOp block not found")
    if text.count(OLD) != 1:
        raise SystemExit(f"{path}: BuildSelectOp block matched more than once")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(OLD, NEW, 1))
    print(f"{path}: patched BuildSelectOp")


if __name__ == "__main__":
    main()
