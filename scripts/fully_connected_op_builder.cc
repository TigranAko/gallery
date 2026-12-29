// Copyright (c) Qualcomm Innovation Center, Inc.
// All Rights Reserved.

#include "litert/vendors/qualcomm/core/builders/fully_connected_op_builder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "QnnOpDef.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/builders/cast_op_builder.h"
#include "litert/vendors/qualcomm/core/builders/op_builder.h"
#include "litert/vendors/qualcomm/core/builders/quantize_op_builder.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/tensor_pool.h"
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "litert/vendors/qualcomm/core/utils/miscs.h"
#include "litert/vendors/qualcomm/core/wrappers/op_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace qnn {

namespace {
constexpr int kBiasIdx = 2;
// QNN HTP breaks per-channel FullyConnected weights with more than 32768
// output channels: it inserts a q::NullRequant over the transposed weight
// (tiled into tens of thousands of sub-ops -> std::bad_alloc during prepare)
// or silently produces all-zero outputs.  Split large FCs into chunks below
// that limit and concatenate the quantized outputs.
constexpr std::uint32_t kMaxFcChannelsPerOp = 32768;

std::vector<OpWrapper> BuildFullyConnectedOpImp(
    TensorPool& tensor_pool, const TensorWrapper& input_tensor,
    const TensorWrapper& weight_tensor, const TensorWrapper* bias_tensor,
    const TensorWrapper& output_tensor, bool keep_num_dims) {
  std::vector<OpWrapper> res;

  OpWrapper& fully_connected_op = CreateOpWrapper(res, QNN_OP_FULLY_CONNECTED);
  fully_connected_op.AddInputTensor(input_tensor);
  fully_connected_op.AddInputTensor(weight_tensor);
  if (bias_tensor != nullptr) {
    fully_connected_op.AddInputTensor(*bias_tensor);
  }

  if (keep_num_dims) {
    auto& input_dims = input_tensor.GetDimensions();
    std::uint32_t input_size = std::accumulate(
        input_dims.begin(), input_dims.end(), 1, std::multiplies<>());
    const std::uint32_t num_units = weight_tensor.GetDimension(0);
    const std::uint32_t num_input_elem = weight_tensor.GetDimension(1);

    // input_size must be divisible by num_input_elem. This should be validated
    // by QNN.
    const std::uint32_t batch_size = input_size / num_input_elem;
    // QNN output should always be rank 2
    TensorWrapper& fully_connected_out = tensor_pool.CloneNativeTensorFrom(
        output_tensor, {batch_size, num_units});
    fully_connected_op.AddOutputTensor(fully_connected_out);

    OpWrapper& reshape_op = CreateOpWrapper(res, QNN_OP_RESHAPE);
    reshape_op.AddInputTensor(fully_connected_out);
    reshape_op.AddOutputTensor(output_tensor);
  } else {
    fully_connected_op.AddOutputTensor(output_tensor);
  }

  return res;
}

std::vector<OpWrapper> BuildInt16FullyConnectedOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, bool keep_num_dims) {
  std::vector<OpWrapper> res;

  constexpr std::int32_t kWeightChannelAxis = 0;
  TensorWrapper& weight_tensor = inputs[1];
  if (weight_tensor.IsPerTensorQuant()) {
    const auto& weight_quant = std::get<ScaleOffsetQuantizeParamsWrapper>(
        weight_tensor.GetQuantParams());
    QuantizeParamsWrapperVariant per_channel_quant{
        std::in_place_type<AxisScaleOffsetQuantizeParamsWrapper>,
        kWeightChannelAxis, weight_tensor.GetDimension(kWeightChannelAxis),
        weight_quant.GetScale(), weight_quant.GetZeroPoint()};
    weight_tensor.SetQuantParams(per_channel_quant);
  } else if (!weight_tensor.IsPerChannelQuant() &&
             !std::holds_alternative<BwAxisScaleOffsetQuantizeParamsWrapper>(
                 weight_tensor.GetQuantParams())) {
    QNN_LOG_ERROR(
        "INT16 FullyConnected with int8/int4 weight only supports per-channel "
        "quantized weight.");
    return {};
  }

  const TensorWrapper& input_tensor = inputs[0];
  const TensorWrapper& output_tensor = outputs[0];

  // QNN HTP does not support FP32 I/O for FullyConnected.  The FP16/HMX path
  // produces zero outputs on SM8635/V73, so use the native INT16 activation
  // path (a16w8) instead.  INT16 gives +-32767*scale range with 1 LSB
  // resolution; 1/64 keeps +-512 range for typical LLM activations.
  float input_scale = 0.015625f;
  float output_scale = 0.015625f;
  if (const char* s = std::getenv("F6_FC_IN_SCALE")) {
    const float v = static_cast<float>(std::atof(s));
    if (v > 0.0f) input_scale = v;
  }
  if (const char* s = std::getenv("F6_FC_OUT_SCALE")) {
    const float v = static_cast<float>(std::atof(s));
    if (v > 0.0f) output_scale = v;
  }

  const auto* axis_q = std::get_if<AxisScaleOffsetQuantizeParamsWrapper>(
      &weight_tensor.GetQuantParams());
  std::vector<float> weight_scales;
  std::vector<std::int32_t> weight_zps;
  if (axis_q != nullptr) {
    weight_scales = axis_q->GetScales();
    weight_zps = axis_q->GetZeroPoints();
  }

  const TensorWrapper* bias_tensor = nullptr;
  absl::Span<const float> bias_data;
  if (kBiasIdx < inputs.size()) {
    bias_tensor = &inputs[kBiasIdx].get();
    if (!bias_tensor->IsF32() || !bias_tensor->IsTensorStatic()) {
      return {};
    }
    const auto data = bias_tensor->GetTensorData<float>();
    if (!data.has_value()) {
      return {};
    }
    bias_data = *data;
    if (weight_scales.empty()) {
      const auto& weight_quant = weight_tensor.GetQuantParams();
      if (const auto* so_q =
              std::get_if<ScaleOffsetQuantizeParamsWrapper>(&weight_quant)) {
        weight_scales.assign(bias_data.size(), so_q->GetScale());
      } else if (const auto* bw_q =
                     std::get_if<BwScaleOffsetQuantizeParamsWrapper>(
                         &weight_quant)) {
        weight_scales.assign(bias_data.size(), bw_q->GetScale());
      } else {
        return {};
      }
    }
    if (weight_scales.size() != bias_data.size()) {
      return {};
    }
    for (size_t i = 0; i < bias_data.size(); ++i) {
      if (input_scale * weight_scales[i] <= 0.0f) {
        return {};
      }
    }
  }

  auto make_bias_q = [&](std::size_t start, std::size_t count,
                         const std::vector<std::uint32_t>& dims)
      -> const TensorWrapper* {
    if (bias_tensor == nullptr) {
      return nullptr;
    }
    std::vector<std::int32_t> bias_q_data(count);
    std::vector<float> bias_scales(count);
    std::vector<std::int32_t> bias_zps(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t idx = start + i;
      bias_scales[i] = input_scale * weight_scales[idx];
      const float scaled = bias_data[idx] / bias_scales[i];
      const float clamped =
          std::max(-2147483648.0f, std::min(2147483647.0f, scaled));
      bias_q_data[i] = static_cast<std::int32_t>(std::llround(clamped));
    }
    AxisScaleOffsetQuantizeParamsWrapper bias_qparams(
        kWeightChannelAxis, absl::MakeConstSpan(bias_scales),
        absl::MakeConstSpan(bias_zps));
    TensorWrapper& bias_q_tensor = tensor_pool.CreateStaticTensor(
        QNN_DATATYPE_SFIXED_POINT_32, bias_qparams, dims,
        sizeof(std::int32_t) * bias_q_data.size(), bias_q_data.data());
    return &bias_q_tensor;
  };

  ScaleOffsetQuantizeParamsWrapper input_qparams(input_scale, 0);
  TensorWrapper& input_q = tensor_pool.CreateNativeTensor(
      QNN_DATATYPE_SFIXED_POINT_16, input_qparams,
      input_tensor.GetDimensions());
  res.emplace_back(CreateQuantizeOp(input_tensor, input_q));

  ScaleOffsetQuantizeParamsWrapper output_qparams(output_scale, 0);
  TensorWrapper& output_q = tensor_pool.CreateNativeTensor(
      QNN_DATATYPE_SFIXED_POINT_16, output_qparams,
      output_tensor.GetDimensions());

  const std::uint32_t num_units = weight_tensor.GetDimension(0);
  const std::uint32_t num_input_elem = weight_tensor.GetDimension(1);
  std::optional<absl::Span<const std::int8_t>> weight_data;
  if (axis_q != nullptr && weight_tensor.IsTensorStatic()) {
    weight_data = weight_tensor.GetTensorData<std::int8_t>();
  }
  const bool can_split =
      num_units > kMaxFcChannelsPerOp && weight_data.has_value() &&
      weight_data->size() ==
          static_cast<std::size_t>(num_units) * num_input_elem &&
      weight_scales.size() == num_units && weight_zps.size() == num_units &&
      !weight_tensor.GetDimensions().empty() &&
      !output_tensor.GetDimensions().empty() &&
      output_tensor.GetDimensions().back() == num_units;

  if (!can_split) {
    const TensorWrapper* bias_q = nullptr;
    if (bias_tensor != nullptr) {
      bias_q = make_bias_q(0, bias_data.size(), bias_tensor->GetDimensions());
    }
    auto fc_ops = BuildFullyConnectedOpImp(tensor_pool, input_q, weight_tensor,
                                           bias_q, output_q, keep_num_dims);
    std::move(fc_ops.begin(), fc_ops.end(), std::back_inserter(res));
  } else {
    QNN_LOG_INFO(
        "Splitting INT16 FullyConnected with %u output channels into "
        "%u-channel chunks.",
        num_units, kMaxFcChannelsPerOp);
    std::vector<const TensorWrapper*> chunk_outputs;
    const std::uint32_t num_chunks =
        (num_units + kMaxFcChannelsPerOp - 1) / kMaxFcChannelsPerOp;
    const std::uint32_t base_chunk = num_units / num_chunks;
    const std::uint32_t extra_chunks = num_units % num_chunks;
    std::uint32_t start = 0;
    for (std::uint32_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
      const std::uint32_t count =
          base_chunk + (chunk_idx < extra_chunks ? 1 : 0);
      std::vector<float> chunk_scales(weight_scales.begin() + start,
                                      weight_scales.begin() + start + count);
      std::vector<std::int32_t> chunk_zps(weight_zps.begin() + start,
                                          weight_zps.begin() + start + count);
      AxisScaleOffsetQuantizeParamsWrapper chunk_wq(
          kWeightChannelAxis, absl::MakeConstSpan(chunk_scales),
          absl::MakeConstSpan(chunk_zps));
      std::vector<std::uint32_t> weight_chunk_dims =
          weight_tensor.GetDimensions();
      weight_chunk_dims[0] = count;
      // Reference the original weight buffer instead of copying each chunk:
      // the source tensor (or TFLite model buffer) outlives graph composition
      // and QNN copies static tensor data into the graph itself.
      TensorWrapper& weight_chunk = tensor_pool.CreateStaticTensorWithSuffix(
          QNN_DATATYPE_SFIXED_POINT_8, chunk_wq, weight_chunk_dims, "_fcchunk",
          sizeof(std::int8_t) * count * num_input_elem,
          weight_data->data() +
              static_cast<std::size_t>(start) * num_input_elem,
          false);
      const TensorWrapper* bias_chunk = nullptr;
      if (bias_tensor != nullptr) {
        std::vector<std::uint32_t> bias_chunk_dims =
            bias_tensor->GetDimensions();
        if (bias_chunk_dims.empty()) {
          bias_chunk_dims = {count};
        } else {
          bias_chunk_dims[0] = count;
        }
        bias_chunk = make_bias_q(start, count, bias_chunk_dims);
      }
      std::vector<std::uint32_t> output_chunk_dims =
          output_tensor.GetDimensions();
      output_chunk_dims.back() = count;
      TensorWrapper& output_chunk = tensor_pool.CreateNativeTensor(
          QNN_DATATYPE_SFIXED_POINT_16, output_qparams, output_chunk_dims);
      auto fc_ops = BuildFullyConnectedOpImp(tensor_pool, input_q,
                                             weight_chunk, bias_chunk,
                                             output_chunk, keep_num_dims);
      std::move(fc_ops.begin(), fc_ops.end(), std::back_inserter(res));
      chunk_outputs.push_back(&output_chunk);
      start += count;
    }
    OpWrapper& concat_op = CreateOpWrapper(res, QNN_OP_CONCAT);
    for (const TensorWrapper* chunk_output : chunk_outputs) {
      concat_op.AddInputTensor(*chunk_output);
    }
    concat_op.AddOutputTensor(output_q);
    concat_op.AddScalarParam<std::uint32_t>(
        QNN_OP_CONCAT_PARAM_AXIS,
        static_cast<std::uint32_t>(output_tensor.GetDimensions().size() - 1));
  }

  OpWrapper& dequantize_op = CreateOpWrapper(res, QNN_OP_DEQUANTIZE);
  dequantize_op.AddInputTensor(output_q);
  dequantize_op.AddOutputTensor(output_tensor);
  return res;
}
}  // namespace

std::vector<OpWrapper> BuildFullyConnectedOp(
    TensorPool& tensor_pool, const std::vector<TensorWrapperRef>& inputs,
    const std::vector<TensorWrapperRef>& outputs, bool keep_num_dims,
    bool use_int64_bias_as_int32, SdkVersion sdk_version) {
  if (inputs.size() < 2 || outputs.empty()) {
    return {};
  }

  const bool has_bias = kBiasIdx < inputs.size();
  if (inputs[0].get().IsF32() && inputs[1].get().IsQuantI8() &&
      outputs[0].get().IsF32() &&
      (!has_bias || inputs[kBiasIdx].get().IsF32())) {
    return BuildInt16FullyConnectedOp(tensor_pool, inputs, outputs,
                                      keep_num_dims);
  }

  const TensorWrapper& input_tensor = inputs[0];
  TensorWrapper& weight_tensor = inputs[1];
  // Treat a8w2 as a8w4 if sdk version < 2.47.0.
  if (input_tensor.IsQuantI8() && weight_tensor.IsQuantI8() &&
      weight_tensor.IsQuantBitwidth(kQuantBitWidth2) &&
      sdk_version < SdkVersion{2, 47, 0}) {
    QNN_LOG_WARNING(
        "Aggressively convert the a8w2 Fully Connected Op to a8w4.");
    weight_tensor.SetQuantBitwidth(kQuantBitWidth4);
  }

  const TensorWrapper* bias_tensor = nullptr;
  if (has_bias) {
    bias_tensor = &inputs[kBiasIdx].get();
    if (use_int64_bias_as_int32 && bias_tensor->IsTensorStatic() &&
        bias_tensor->GetDataType() == QNN_DATATYPE_INT_64) {
      auto* converted_bias_tensor =
          tensor_pool.ConvertStaticTensorFrom<std::int32_t>(*bias_tensor);
      if (converted_bias_tensor == nullptr) {
        return {};
      }
      bias_tensor = converted_bias_tensor;
      QNN_LOG_WARNING(
          "Convert bias tensor in fully connected op from int64 to int32.");
    }
  }

  return BuildFullyConnectedOpImp(tensor_pool, input_tensor, weight_tensor,
                                  bias_tensor, outputs[0], keep_num_dims);
}

}  // namespace qnn
