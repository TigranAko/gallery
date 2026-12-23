#!/usr/bin/env python3
"""Apply the LiteRT-LM SRQ recipe (INT16 activations / INT8 weights) to the
Gemma3-1B Q8 (weight-only INT8) TFLite model using litert_quantizer."""
import argparse
import gc
import os
import resource
import time

import numpy as np

from litert_quantizer import algorithm_manager
from litert_quantizer import qtyping
from litert_quantizer import quantizer
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize
from litert_quantizer.utils import calibration_utils
from litert_quantizer.utils import tfl_flatbuffer_utils

# litert_quantizer 0.13.0 reshapes empty buffers (inputs / activations) as if
# they were constant tensors. Treat zero-sized buffers as absent.
_orig_get_tensor_data = tfl_flatbuffer_utils.get_tensor_data


def _get_tensor_data(tensor, buffers):
  buf = buffers[tensor.buffer]
  data = getattr(buf, 'data', None)
  if data is None:
    return None
  try:
    if len(data) == 0:
      return None
  except TypeError:
    if getattr(data, 'size', 0) == 0:
      return None
  return _orig_get_tensor_data(tensor, buffers)


tfl_flatbuffer_utils.get_tensor_data = _get_tensor_data


def _add_stablehlo_composite_graph_recipe(
    q: quantizer.Quantizer,
    norm_regex: str = '^(?!.*(rotated|rotate|reshaped)).*[rR][mM][sS]_?[nN][oO][rR][mM].*',
    activation_num_bits: int = 8,
) -> quantizer.Quantizer:
  q.update_quantization_recipe(
      regex=norm_regex,
      operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
      algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
  )
  for op in [
      qtyping.TFLOperationName.INPUT,
      qtyping.TFLOperationName.OUTPUT,
      qtyping.TFLOperationName.STABLEHLO_COMPOSITE,
  ]:
    q.add_static_config(
        regex=norm_regex,
        operation_name=op,
        activation_num_bits=activation_num_bits,
        weight_num_bits=8,
    )
  return q


def add_main_model_quant_recipe(
    q: quantizer.Quantizer,
    allow_float_operations: bool = True,
    a16w8: bool = False,
    attn_bits: int = 0,
) -> quantizer.Quantizer:
  activation_num_bits = 16 if a16w8 else 8
  print(f'--- Using {activation_num_bits}-bit activation for main model.')
  q.add_static_config(
      regex='.*',
      operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
      activation_num_bits=activation_num_bits,
      weight_num_bits=8,
  )
  q.add_static_config(
      regex='.*rotated.*',
      operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
      activation_num_bits=16,
      weight_num_bits=4,
      weight_granularity=qtyping.QuantGranularity.TENSORWISE,
  )
  if attn_bits in [8, 16]:
    q.add_static_config(
        regex='.*dot_product_attention.*',
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        activation_num_bits=attn_bits,
        weight_num_bits=8,
    )
  if allow_float_operations:
    q = _add_stablehlo_composite_graph_recipe(
        q,
        norm_regex='.*(q_norm|k_norm).*',
        activation_num_bits=16,
    )
    q.update_quantization_recipe(
        regex='^(?!.*(q_norm|k_norm)).*',
        operation_name=qtyping.TFLOperationName.STABLEHLO_COMPOSITE,
        algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
    )
    q.update_quantization_recipe(
        regex='.*(post_qkv|(DecoderLayer|decoder_layer)_[0-9]+;).*',
        operation_name=qtyping.TFLOperationName.ADD,
        algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
    )
    q.update_quantization_recipe(
        regex='.*apply_skip_scale.*',
        operation_name=qtyping.TFLOperationName.MUL,
        algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
    )
  else:
    q.add_static_config(
        regex='.*(post_qkv|(DecoderLayer|decoder_layer)_[0-9]+;).*',
        operation_name=qtyping.TFLOperationName.ADD,
        activation_num_bits=16,
        weight_num_bits=8,
    )
    q.add_static_config(
        regex='.*apply_skip_scale.*',
        operation_name=qtyping.TFLOperationName.MUL,
        activation_num_bits=16,
        weight_num_bits=8,
    )
    norm_activation_num_bits = 16
    q.add_static_config(
        regex='.*',
        operation_name=qtyping.TFLOperationName.STABLEHLO_COMPOSITE,
        activation_num_bits=norm_activation_num_bits,
        weight_num_bits=8,
    )
    q = _add_stablehlo_composite_graph_recipe(
        q, activation_num_bits=norm_activation_num_bits
    )
  return q


def _get_signature_data(alignment_utils, signature_tensor_names):
  signature_data = {}
  for sig_key, runner in alignment_utils._signature_runners.items():
    for signature_tensor_name in signature_tensor_names:
      if (signature_tensor_name in runner.get_input_details() or
          signature_tensor_name in runner.get_output_details()):
        if sig_key not in signature_data:
          signature_data[sig_key] = []
        signature_data[sig_key].append(signature_tensor_name)
  print(f'Aligning kv cache for {signature_data}')
  return signature_data


def _align_kv_tensors(signature_tensor_names, alignment_utils,
                      calibration_results, aux_alignment_utils,
                      aux_calibration_results):
  signature_data_main = _get_signature_data(
      alignment_utils, signature_tensor_names
  )
  if not signature_data_main:
    return None, None
  min_val, max_val = alignment_utils.align_quant_stats(
      calibration_results, signature_data_main
  )
  if aux_alignment_utils and aux_calibration_results is not None:
    signature_data_aux = _get_signature_data(
        aux_alignment_utils, signature_tensor_names
    )
    if signature_data_aux:
      aux_alignment_utils.update_quant_stats(
          aux_calibration_results, signature_data_aux, min_val, max_val
      )
  return min_val, max_val


def align_kv_cache_params(calibration_results, model_path,
                          kv_cache_k_patterns, kv_cache_v_patterns):
  main_model_utils = calibration_utils.CalibrationQsvAlignmentUtils(
      model_path
  )
  max_idx = -1
  kv_patterns = list(kv_cache_k_patterns) + list(kv_cache_v_patterns)
  import re
  for pattern in kv_patterns:
    prefix = pattern.split('{}')[0]
    regex = re.compile(f'{prefix}(\\d+)')
    for runner in main_model_utils._signature_runners.values():
      for name in runner.get_input_details():
        m = regex.match(name)
        if m:
          max_idx = max(max_idx, int(m.group(1)))
      for name in runner.get_output_details():
        m = regex.match(name)
        if m:
          max_idx = max(max_idx, int(m.group(1)))
  num_layers = max_idx + 1
  for i in range(num_layers):
    print(f'--- Aligning KV cache for layer {i} ...')
    _align_kv_tensors(
        [p.format(i) for p in kv_cache_k_patterns],
        main_model_utils,
        calibration_results,
        None,
        None,
    )
    _align_kv_tensors(
        [p.format(i) for p in kv_cache_v_patterns],
        main_model_utils,
        calibration_results,
        None,
        None,
    )
  print(f'--- Aligned {num_layers} layers of KV cache.')
  del main_model_utils
  gc.collect()


def symmetrize_special_tensors(calibration_result):
  """Make mask and final-logits ranges symmetric around zero -> zero_point 0."""
  sym_keys = []
  for name, qsv in calibration_result.items():
    if not qsv or 'min' not in qsv or 'max' not in qsv:
      continue
    base = name
    if (base.endswith('mask:0') or base == 'decode_mask:0' or
        base == 'StatefulPartitionedCall:52'):
      bound = float(max(np.max(np.abs(qsv['min'])),
                        np.max(np.abs(qsv['max']))))
      qsv['min'] = np.full_like(qsv['min'], -bound)
      qsv['max'] = np.full_like(qsv['max'], bound)
      sym_keys.append(name)
  print('--- Symmetrized tensors:', sym_keys)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('model')
  ap.add_argument('calibration')
  ap.add_argument('output')
  ap.add_argument('--no-align', action='store_true')
  ap.add_argument('--allow-float', action='store_true')
  ap.add_argument('--a8', action='store_true')
  ap.add_argument('--keep-mask-float', dest='keep_mask_float',
                  action='store_true', default=True,
                  help='Keep the attention mask model input in float32. The '
                       'generic LiteRT-LM executor cannot write an int16 mask.')
  ap.add_argument('--quantize-mask', dest='keep_mask_float',
                  action='store_false')
  ap.add_argument('--keep-logits-float', dest='keep_logits_float',
                  action='store_true', default=True,
                  help='Keep the logits model output in float32. The generic '
                       'LiteRT-LM sampler only accepts f16/f32 logits.')
  ap.add_argument('--quantize-logits', dest='keep_logits_float',
                  action='store_false')
  args = ap.parse_args()

  t0 = time.time()
  calibration_result, _ = calibration_utils.load_calibration_results(
      args.calibration
  )
  print('loaded calibration: %d tensors' % len(calibration_result), flush=True)
  symmetrize_special_tensors(calibration_result)
  if not args.no_align:
    align_kv_cache_params(
        calibration_result,
        args.model,
        ['kv_cache_k_{}', 'kv_slice_k_{}'],
        ['kv_cache_v_{}', 'kv_slice_v_{}'],
    )

  gc.collect()
  print('rss=%dMB t=%.1fs' % (
      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
      time.time() - t0), flush=True)

  t1 = time.time()
  # quantize.py overrides INPUT with a skip regex for combined models; our
  # standalone decode/prefill model has no embedding input, so keep default.
  q = quantizer.Quantizer(args.model)
  print('Quantizer loaded %.1fs rss=%dMB' % (
      time.time() - t1,
      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024), flush=True)
  q = add_main_model_quant_recipe(
      q,
      allow_float_operations=args.allow_float,
      a16w8=not args.a8,
  )
  if args.keep_mask_float:
    # The generic LiteRT-LM executor initializes the attention mask as bool /
    # f16 / f32 only. Keep the graph input float and quantize at the boundary.
    q.update_quantization_recipe(
        regex='.*mask.*',
        operation_name=qtyping.TFLOperationName.INPUT,
        algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
    )
  if args.keep_logits_float:
    # The generic sampler accepts f16/f32 logits only.
    for regex in ('.*logits.*', '.*StatefulPartitionedCall:52.*',
                  '.*StatefulPartitionedCall_1:52.*'):
      q.update_quantization_recipe(
          regex=regex,
          operation_name=qtyping.TFLOperationName.OUTPUT,
          algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
      )
  print('recipe ready, tensors=%d, starting quantize...' %
        len(calibration_result), flush=True)
  t2 = time.time()
  result = q.quantize(calibration_result, enable_progress_report=True)
  print('quantize done %.1fs rss=%dMB model=%d bytes' % (
      time.time() - t2,
      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
      len(result.quantized_model)), flush=True)
  t3 = time.time()
  result.export_model(args.output, overwrite=True)
  print('exported %s (%d bytes) %.1fs' % (
      args.output, os.path.getsize(args.output), time.time() - t3),
      flush=True)


if __name__ == '__main__':
  main()
