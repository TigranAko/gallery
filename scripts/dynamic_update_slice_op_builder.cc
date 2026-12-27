// Copyright (c) Qualcomm Innovation Center, Inc.
// All Rights Reserved.
//
// Generic DynamicUpdateSlice lowering for QNN HTP.
//
// TFLite DynamicUpdateSlice(operand, update, start_indices) writes `update`
// into `operand` at `start_indices`.  The upstream 2.5.0 builder hardcodes a
// Gemma2 layout (time axis = 1, update extent = 1) and therefore corrupts
// Gemma3/Qwen KV caches.  This implementation finds the single axis where
// operand and update differ and lowers the op to QNN ScatterElements:
//
//   indices = start + arange(update_dim[axis]) along `axis`, broadcast over
//             the update shape
//   output  = ScatterElements(operand, indices, update, axis, reduction=NONE)
//
// It supports any axis and any update extent (including extent 1) and keeps
// the exact TFLite semantics for the KV-cache pattern used by LiteRT-LM
// models (all start_indices components except the target axis are zero).

#include "litert/vendors/qualcomm/core/builders/dynamic_update_slice_op_builder.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"
#include "QnnOpDef.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt

namespace qnn {
namespace {
constexpr int kInputIdx = 0;
constexpr int kUpdateIdx = 1;
constexpr int kIndicesIdx = 2;
constexpr int kOutputIdx = 0;

std::string FormatDims(const std::vector<std::uint32_t>& dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i > 0) out += ",";
    out += std::to_string(dims[i]);
  }
  out += "]";
  return out;
}

void LogDimsError(const char* message,
                  const std::vector<std::uint32_t>& operand_dims,
                  const std::vector<std::uint32_t>& update_dims) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%s operand=%s update=%s", message,
                FormatDims(operand_dims).c_str(),
                FormatDims(update_dims).c_str());
  QNN_LOG_ERROR("%s", buf);
}
}  // namespace

std::vector<OpWrapper> BuildDynamicUpdateSliceOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs) {
  std::vector<OpWrapper> res;

  auto& input_tensor = inputs[kInputIdx].get();
  auto& update_tensor = inputs[kUpdateIdx].get();
  auto& indices_tensor = inputs[kIndicesIdx].get();
  auto& output_tensor = outputs[kOutputIdx].get();

  if (input_tensor.GetRank() != update_tensor.GetRank() ||
      input_tensor.GetRank() == 0) {
    QNN_LOG_ERROR(
        "%s",
        "DynamicUpdateSlice requires operand and update to have the same "
        "non-zero rank.");
    return {};
  }

  if (indices_tensor.GetDataType() != QNN_DATATYPE_INT_32) {
    QNN_LOG_ERROR(
        "%s",
        "DynamicUpdateSlice only supports QNN_DATATYPE_INT_32 start_indices.");
    return {};
  }

  // Copy the dimension vectors: creating intermediate tensors below appends
  // to the TensorPool and must not leave us holding dangling references.
  const std::vector<std::uint32_t> input_dims = input_tensor.GetDimensions();
  const std::vector<std::uint32_t> update_dims =
      update_tensor.GetDimensions();
  const std::size_t rank = input_dims.size();

  // Find the single axis where operand and update differ.
  int target_axis = -1;
  for (std::size_t i = 0; i < rank; ++i) {
    if (input_dims[i] == update_dims[i]) {
      continue;
    }
    if (target_axis != -1) {
      LogDimsError(
          "DynamicUpdateSlice only supports a single differing axis between "
          "operand and update.",
          input_dims, update_dims);
      return {};
    }
    if (update_dims[i] > input_dims[i]) {
      LogDimsError(
          "DynamicUpdateSlice update dimension exceeds operand dimension.",
          input_dims, update_dims);
      return {};
    }
    target_axis = static_cast<int>(i);
  }
  if (target_axis == -1) {
    // With equal operand/update shapes the slice covers the whole operand, so
    // TFLite semantics require start_indices to be zero and the result is
    // simply the update tensor.  This occurs when max_num_tokens equals the
    // prefill_1024 length.  Emit an explicit copy (add scalar zero) so the
    // output remains a distinct, materialized tensor.
    if (!update_tensor.IsQuant() && !input_tensor.IsQuant()) {
      const Qnn_DataType_t dtype = update_tensor.GetDataType();
      const std::size_t elem_size = GetDataTypeSize(dtype);
      if (elem_size > 0) {
        std::vector<std::uint8_t> zero_data(elem_size, 0);
        TensorWrapper& zero_tensor = tensor_pool.CreateStaticTensor(
            dtype, QuantizeParamsWrapperVariant{}, {1},
            static_cast<std::uint32_t>(zero_data.size()), zero_data.data());
        OpWrapper& copy_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_ADD);
        copy_op.AddInputTensor(zero_tensor);
        copy_op.AddInputTensor(update_tensor);
        copy_op.AddOutputTensor(output_tensor);
        return res;
      }
    }
    OpWrapper& copy_op = CreateOpWrapper(res, QNN_OP_RESHAPE);
    copy_op.AddInputTensor(update_tensor);
    copy_op.AddOutputTensor(output_tensor);
    return res;
  }

  const std::uint32_t extent = update_dims[target_axis];

  // start_indices is [rank] with zeros on every axis except target_axis, so
  // ReduceSum gives the scalar start position along the target axis.
  auto& reduce_sum_op = CreateOpWrapper(res, QNN_OP_REDUCE_SUM);
  reduce_sum_op.AddInputTensor(indices_tensor);

  std::vector<std::uint32_t> axis_data = {0};
  TensorWrapper& axis_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_UINT_32, QuantizeParamsWrapperVariant{}, {1},
      sizeof(std::uint32_t), axis_data.data());
  reduce_sum_op.AddTensorParam(QNN_OP_REDUCE_SUM_PARAM_AXES, axis_tensor);

  TensorWrapper& one_dim_index =
      tensor_pool.CloneNativeTensorFrom(indices_tensor, {1});
  reduce_sum_op.AddOutputTensor(one_dim_index);

  // range = [0, 1, ..., extent - 1]
  std::vector<std::uint32_t> range_dims = {extent};
  std::vector<std::int32_t> range_data(extent);
  std::iota(range_data.begin(), range_data.end(), 0);
  TensorWrapper& range_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_INT_32, QuantizeParamsWrapperVariant{}, range_dims,
      extent * sizeof(std::int32_t), range_data.data());

  // idx_1d = range + start
  OpWrapper& add_start_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_ADD);
  add_start_op.AddInputTensor(range_tensor);
  add_start_op.AddInputTensor(one_dim_index);
  TensorWrapper& idx_1d = tensor_pool.CreateNativeTensor(
      QNN_DATATYPE_INT_32, QuantizeParamsWrapperVariant{}, range_dims);
  add_start_op.AddOutputTensor(idx_1d);

  // Reshape to [1, ..., extent, ..., 1] so it broadcasts along target_axis.
  std::vector<std::uint32_t> bcast_dims(rank, 1);
  bcast_dims[target_axis] = extent;
  OpWrapper& reshape_op = CreateOpWrapper(res, QNN_OP_RESHAPE);
  reshape_op.AddInputTensor(idx_1d);
  TensorWrapper& idx_reshaped =
      tensor_pool.CloneNativeTensorFrom(idx_1d, bcast_dims);
  reshape_op.AddOutputTensor(idx_reshaped);

  // Broadcast to the full update shape by adding zeros shaped like the update
  // with target_axis collapsed to 1.
  std::vector<std::uint32_t> zero_dims = update_dims;
  zero_dims[target_axis] = 1;
  std::size_t zero_count = 1;
  for (std::uint32_t d : zero_dims) {
    zero_count *= d;
  }
  std::vector<std::int32_t> zero_data(zero_count, 0);
  TensorWrapper& zero_tensor = tensor_pool.CreateStaticTensor(
      QNN_DATATYPE_INT_32, QuantizeParamsWrapperVariant{}, zero_dims,
      zero_count * sizeof(std::int32_t), zero_data.data());

  OpWrapper& broadcast_op = CreateOpWrapper(res, QNN_OP_ELEMENT_WISE_ADD);
  broadcast_op.AddInputTensor(idx_reshaped);
  broadcast_op.AddInputTensor(zero_tensor);
  TensorWrapper& indices_full = tensor_pool.CreateNativeTensor(
      QNN_DATATYPE_INT_32, QuantizeParamsWrapperVariant{}, update_dims);
  broadcast_op.AddOutputTensor(indices_full);

  // QNN HTP on V73 only provides a working ScatterElements candidate for
  // FLOAT_16 data/updates; the FLOAT_32 candidate declines at prepare time
  // (0x3ea / "No constructible op for q::ScatterElements_opt").  Cast F32
  // data/updates to F16 around the scatter and cast the result back so the
  // op keeps TFLite semantics for any floating-point KV cache layout.
  const bool needs_f16_cast =
      !input_tensor.IsQuant() && !update_tensor.IsQuant() &&
      input_tensor.GetDataType() == QNN_DATATYPE_FLOAT_32 &&
      update_tensor.GetDataType() == QNN_DATATYPE_FLOAT_32;

  auto add_scatter = [&](TensorWrapper& data, TensorWrapper& updates,
                         TensorWrapper& out) {
    OpWrapper& scatter_op = CreateOpWrapper(res, QNN_OP_SCATTER_ELEMENTS);
    scatter_op.AddInputTensor(data);
    scatter_op.AddInputTensor(indices_full);
    scatter_op.AddInputTensor(updates);
    scatter_op.AddOutputTensor(out);
    scatter_op.AddScalarParam<std::uint32_t>(
        QNN_OP_SCATTER_ELEMENTS_PARAM_AXIS,
        static_cast<std::uint32_t>(target_axis));
    scatter_op.AddScalarParam<std::uint32_t>(
        QNN_OP_SCATTER_ELEMENTS_PARAM_REDUCTION,
        QNN_OP_SCATTER_ELEMENTS_REDUCTION_NONE);
  };

  if (needs_f16_cast) {
    const std::vector<std::uint32_t> output_dims =
        output_tensor.GetDimensions();
    TensorWrapper& data_f16 = tensor_pool.CreateNativeTensor(
        QNN_DATATYPE_FLOAT_16, QuantizeParamsWrapperVariant{}, input_dims);
    TensorWrapper& update_f16 = tensor_pool.CreateNativeTensor(
        QNN_DATATYPE_FLOAT_16, QuantizeParamsWrapperVariant{}, update_dims);
    TensorWrapper& output_f16 = tensor_pool.CreateNativeTensor(
        QNN_DATATYPE_FLOAT_16, QuantizeParamsWrapperVariant{}, output_dims);

    OpWrapper& cast_data = CreateOpWrapper(res, QNN_OP_CAST);
    cast_data.AddInputTensor(input_tensor);
    cast_data.AddOutputTensor(data_f16);
    OpWrapper& cast_update = CreateOpWrapper(res, QNN_OP_CAST);
    cast_update.AddInputTensor(update_tensor);
    cast_update.AddOutputTensor(update_f16);

    add_scatter(data_f16, update_f16, output_f16);

    OpWrapper& cast_output = CreateOpWrapper(res, QNN_OP_CAST);
    cast_output.AddInputTensor(output_f16);
    cast_output.AddOutputTensor(output_tensor);
  } else {
    add_scatter(input_tensor, update_tensor, output_tensor);
  }
  return res;
}

}  // namespace qnn
