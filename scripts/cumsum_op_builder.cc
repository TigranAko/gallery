// Copyright (c) Qualcomm Innovation Center, Inc.
// All Rights Reserved.
//
// Generic CumulativeSum lowering for QNN HTP.
//
// QNN HTP prepare maps QNN_OP_CUMULATIVE_SUM on the shapes used by Qwen3.5
// prefill graphs to the internal q::QNN_CumulativeSum op, which has no TCM
// migration properties on V73 and aborts graph prepare.  For an inclusive,
// non-reversed cumulative sum along the last axis of extent N we lower it to a
// matrix multiply by an upper-triangular matrix of ones:
//
//   cumsum(x, axis=-1) == x @ triu_ones(N)
//
// For higher-rank input we flatten the leading dimensions to [outer, N],
// multiply by the [N, N] matrix, then reshape back to the output shape.
// Unsupported configurations fall back to the original QNN op.

#include "litert/vendors/qualcomm/core/builders/cumsum_op_builder.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "litert/vendors/qualcomm/core/builders/matmul_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/builders/reshape_op_builder.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "QnnOpDef.h"  // from @qairt

namespace qnn {

namespace {

constexpr std::size_t kInputIndex = 0;
constexpr std::size_t kAxisIndex = 1;
constexpr std::size_t kOutputIndex = 0;
constexpr std::uint32_t kMaxLoweredExtent = 512;

std::vector<OpWrapper> BuildFallbackCumsumOp(
    const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, const bool exclusive,
    const bool reverse) {
  std::vector<OpWrapper> res;
  const TensorWrapper& axis_tensor = inputs[kAxisIndex].get();
  if (!axis_tensor.IsTensorStatic()) {
    return res;
  }
  const auto axis_data = axis_tensor.GetTensorData<std::int32_t>();
  if (!axis_data.has_value()) {
    return res;
  }
  std::uint32_t axis_value =
      (*axis_data)[0] >= 0
          ? (*axis_data)[0]
          : (*axis_data)[0] + inputs[kInputIndex].get().GetRank();
  OpWrapper& cumsum_op = CreateOpWrapper(res, QNN_OP_CUMULATIVE_SUM);
  cumsum_op.AddInputTensor(inputs[kInputIndex]);
  cumsum_op.AddOutputTensor(outputs[kOutputIndex]);
  cumsum_op.AddScalarParam<std::uint32_t>(QNN_OP_CUMULATIVE_SUM_PARAM_AXIS,
                                          axis_value);
  cumsum_op.AddScalarParam<bool>(QNN_OP_CUMULATIVE_SUM_PARAM_EXCLUSIVE,
                                 exclusive);
  cumsum_op.AddScalarParam<bool>(QNN_OP_CUMULATIVE_SUM_PARAM_REVERSE, reverse);
  return res;
}

}  // namespace

std::vector<OpWrapper> BuildCumsumOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, const bool exclusive,
    const bool reverse) {
  const TensorWrapper& input_tensor = inputs[kInputIndex].get();
  const TensorWrapper& axis_tensor = inputs[kAxisIndex].get();
  const TensorWrapper& output_tensor = outputs[kOutputIndex].get();

  if (exclusive || reverse || !axis_tensor.IsTensorStatic()) {
    return BuildFallbackCumsumOp(inputs, outputs, exclusive, reverse);
  }

  const auto axis_data = axis_tensor.GetTensorData<std::int32_t>();
  if (!axis_data.has_value() || axis_data->empty()) {
    return BuildFallbackCumsumOp(inputs, outputs, exclusive, reverse);
  }

  const std::vector<std::uint32_t> input_dims = input_tensor.GetDimensions();
  const std::vector<std::uint32_t> output_dims = output_tensor.GetDimensions();
  if (input_dims.empty() || input_dims != output_dims) {
    return BuildFallbackCumsumOp(inputs, outputs, exclusive, reverse);
  }

  const std::int32_t rank = static_cast<std::int32_t>(input_dims.size());
  const std::int32_t raw_axis = (*axis_data)[0];
  const std::int32_t axis = raw_axis >= 0 ? raw_axis : raw_axis + rank;
  if (axis != rank - 1) {
    return BuildFallbackCumsumOp(inputs, outputs, exclusive, reverse);
  }

  const Qnn_DataType_t data_type = input_tensor.GetDataType();
  const bool supported_type =
      (data_type == QNN_DATATYPE_FLOAT_16 ||
       data_type == QNN_DATATYPE_FLOAT_32) &&
      output_tensor.GetDataType() == data_type &&
      !input_tensor.IsQuant() && !output_tensor.IsQuant();
  if (!supported_type) {
    return BuildFallbackCumsumOp(inputs, outputs, exclusive, reverse);
  }

  const std::uint32_t extent = input_dims.back();
  if (extent == 0 || extent > kMaxLoweredExtent) {
    return BuildFallbackCumsumOp(inputs, outputs, exclusive, reverse);
  }

  std::uint32_t outer = 1;
  for (std::size_t i = 0; i + 1 < input_dims.size(); ++i) {
    outer *= input_dims[i];
  }
  if (outer == 0) {
    return BuildFallbackCumsumOp(inputs, outputs, exclusive, reverse);
  }

  std::vector<OpWrapper> res;

  // Upper-triangular matrix of ones: U[i][j] = 1 for i <= j.
  const std::size_t elem_size = GetDataTypeSize(data_type);
  const std::uint32_t weight_value_bits =
      data_type == QNN_DATATYPE_FLOAT_16 ? 0x3c00u : 0x3f800000u;
  const std::size_t weight_bits_width =
      data_type == QNN_DATATYPE_FLOAT_16 ? 2 : 4;
  std::vector<std::uint8_t> weight_data(
      static_cast<std::size_t>(extent) * extent * elem_size, 0);
  for (std::uint32_t row = 0; row < extent; ++row) {
    for (std::uint32_t col = row; col < extent; ++col) {
      const std::size_t offset =
          (static_cast<std::size_t>(row) * extent + col) * elem_size;
      for (std::size_t b = 0; b < weight_bits_width; ++b) {
        weight_data[offset + b] =
            static_cast<std::uint8_t>((weight_value_bits >> (8 * b)) & 0xffu);
      }
    }
  }
  TensorWrapper& weight_tensor = tensor_pool.CreateStaticTensor(
      data_type, QuantizeParamsWrapperVariant{}, {extent, extent},
      static_cast<std::uint32_t>(weight_data.size()), weight_data.data());

  TensorWrapper& flat_input =
      tensor_pool.CloneNativeTensorFrom(input_tensor, {outer, extent});
  res.emplace_back(CreateReshapeOp(input_tensor, flat_input));

  TensorWrapper& flat_output =
      tensor_pool.CloneNativeTensorFrom(output_tensor, {outer, extent});
  res.emplace_back(
      CreateMatmulOp(flat_input, weight_tensor, flat_output, false, false));

  res.emplace_back(CreateReshapeOp(flat_output, output_tensor));
  return res;
}

}  // namespace qnn
