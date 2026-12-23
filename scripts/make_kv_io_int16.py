#!/usr/bin/env python3
"""Expose KV-cache signature inputs/outputs directly as INT16.

After litert_quantizer, LiteRT-LM signature I/O is FLOAT32 with a boundary
QUANTIZE at each input and a boundary DEQUANTIZE at each output. That forces
the generic NPU executor to quantize/dequantize the whole KV cache outside QNN
on every prefill/decode step. The official SRQ models instead use INT16 KV
cache signature I/O (LitertState allocates the state buffer with the decode
signature's type). This script bypasses those boundary ops for KV cache
tensors only:
  input  FLOAT32 -> QUANTIZE -> INT16  => signature input points at INT16
  INT16 -> DEQUANTIZE -> FLOAT32       => signature output points at INT16
Mask and logits stay FLOAT32 for the generic LiteRT-LM executor.
"""
import os
import sys
import time

from ai_edge_litert import schema_py_generated as schema

import fast_tflite


def bcode(oc):
  return max(int(oc.builtinCode or 0), int(oc.deprecatedBuiltinCode or 0))


def bname(x):
  return x.decode() if isinstance(x, bytes) else str(x)


def main():
  inp, out = sys.argv[1], sys.argv[2]
  mode = sys.argv[3] if len(sys.argv) > 3 else 'both'
  t0 = time.time()
  model = fast_tflite.read_model(inp)
  print('read model %.1fs' % (time.time() - t0), flush=True)

  quantize_idx = [i for i, oc in enumerate(model.operatorCodes)
                  if bcode(oc) == schema.BuiltinOperator.QUANTIZE]
  dequantize_idx = [i for i, oc in enumerate(model.operatorCodes)
                    if bcode(oc) == schema.BuiltinOperator.DEQUANTIZE]
  print('opcode idx quantize=%s dequantize=%s' % (quantize_idx, dequantize_idx))

  removed = set()  # (subgraph_idx, op_idx)
  changed_in = 0
  changed_out = 0
  for sig in model.signatureDefs:
    key = bname(sig.signatureKey)
    sg_idx = sig.subgraphIndex
    sg = model.subgraphs[sg_idx]

    # Count tensor uses (all ops inputs aside from the boundary op).
    def use_count(ti):
      n = 0
      for oi, op in enumerate(sg.operators):
        if (sg_idx, oi) in removed:
          continue
        if ti in op.inputs:
          n += 1
      return n

    # input-side: kv_cache_* signature inputs
    for si in (sig.inputs if mode in ('both', 'in') else []):
      iname = bname(si.name)
      if not iname.startswith('kv_cache_'):
        continue
      ti = si.tensorIndex
      t = sg.tensors[ti]
      if t.type != schema.TensorType.FLOAT32:
        continue
      # Find QUANTIZE op consuming ti and producing INT16.
      found = None
      for oi, op in enumerate(sg.operators):
        if (sg_idx, oi) in removed:
          continue
        if bcode(model.operatorCodes[op.opcodeIndex]) != schema.BuiltinOperator.QUANTIZE:
          continue
        if len(op.inputs) == 1 and op.inputs[0] == ti:
          found = (oi, op)
          break
      if found is None:
        continue
      oi, op = found
      qt = sg.tensors[op.outputs[0]]
      if qt.type != schema.TensorType.INT16:
        continue
      # The float tensor must only be used by this QUANTIZE op.
      consumers = [j for j, o in enumerate(sg.operators)
                   if j != oi and ti in o.inputs]
      if consumers:
        print('  skip input %s/%s: float tensor used by ops %s' %
              (key, iname, consumers))
        continue
      old_ti = si.tensorIndex
      si.tensorIndex = op.outputs[0]
      # LiteRT UnpackSignatures iterates subgraph.inputs, not signature maps.
      # Keep the subgraph input list in sync with the signature tensor.
      if sg.inputs is not None:
        sg.inputs = [si.tensorIndex if x == old_ti else x for x in sg.inputs]
      removed.add((sg_idx, oi))
      changed_in += 1
      if changed_in <= 2:
        print('  in %s %s: tensor %d FLOAT32 -> %d INT16 (drop op %d)' %
              (key, iname, ti, si.tensorIndex, oi))

    # output-side: kv_cache_* signature outputs
    for so in (sig.outputs if mode in ('both', 'out') else []):
      oname = bname(so.name)
      if not oname.startswith('kv_cache_'):
        continue
      ti = so.tensorIndex
      t = sg.tensors[ti]
      if t.type != schema.TensorType.FLOAT32:
        continue
      # Find DEQUANTIZE op producing ti.
      found = None
      for oi, op in enumerate(sg.operators):
        if (sg_idx, oi) in removed:
          continue
        if bcode(model.operatorCodes[op.opcodeIndex]) != schema.BuiltinOperator.DEQUANTIZE:
          continue
        if len(op.outputs) == 1 and op.outputs[0] == ti:
          found = (oi, op)
          break
      if found is None:
        continue
      oi, op = found
      src = op.inputs[0]
      st = sg.tensors[src]
      if st.type != schema.TensorType.INT16:
        continue
      consumers = [j for j, o in enumerate(sg.operators)
                   if j != oi and ti in o.inputs]
      if consumers:
        print('  skip output %s/%s: float tensor used by ops %s' %
              (key, oname, consumers))
        continue
      so.tensorIndex = src
      if sg.outputs is not None:
        sg.outputs = [src if x == ti else x for x in sg.outputs]
      removed.add((sg_idx, oi))
      changed_out += 1
      if changed_out <= 2:
        print('  out %s %s: tensor %d FLOAT32 -> %d INT16 (drop op %d)' %
              (key, oname, ti, src, oi))

  # Drop removed ops per subgraph.
  for sg_idx, sg in enumerate(model.subgraphs):
    if any(s == sg_idx for s, _ in removed):
      drop = {oi for s, oi in removed if s == sg_idx}
      sg.operators = [op for oi, op in enumerate(sg.operators)
                      if oi not in drop]
      print('subgraph %d: dropped %d boundary ops' % (sg_idx, len(drop)))

  print('inputs changed=%d outputs changed=%d' % (changed_in, changed_out))
  t1 = time.time()
  fast_tflite.write_model_fast(model, out)
  print('wrote %s (%d bytes) %.1fs' %
        (out, os.path.getsize(out), time.time() - t1), flush=True)


if __name__ == '__main__':
  main()
