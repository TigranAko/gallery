#!/usr/bin/env python3
"""Fix LiteRT-LM SRQ model signature I/O after litert_quantizer.

The quantizer leaves prefill KV-cache outputs as INT16 when the underlying
DYNAMIC_UPDATE_SLICE output is shared with an in-graph consumer (it cannot
insert a boundary DEQUANTIZE).  LiteRT-LM's LitertState keeps KV cache buffers
in the decode signature's FLOAT32 type, so the prefill graph must expose
FLOAT32 outputs too.  This script inserts a DEQUANTIZE on the signature-output
edge and repoints the prefill signature (and subgraph output list) to it.

Run with ~/gpy (the glibc Python that has ai_edge_litert).
"""
import os
import sys
import time

from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_tflite import write_model_fast


def get_builtin_code(oc):
  return max(int(oc.builtinCode or 0), int(oc.deprecatedBuiltinCode or 0))


def find_opcode(model, builtin):
  for i, oc in enumerate(model.operatorCodes):
    if get_builtin_code(oc) == builtin:
      return i
  return None


def main():
  inp, out = sys.argv[1], sys.argv[2]
  t0 = time.time()
  model = flatbuffer_utils.read_model(inp)
  print('read model %.1fs, subgraphs=%d signatures=%d' %
        (time.time() - t0, len(model.subgraphs), len(model.signatureDefs)),
        flush=True)

  deq_idx = find_opcode(model, schema.BuiltinOperator.DEQUANTIZE)
  if deq_idx is None:
    oc = schema.OperatorCodeT()
    oc.builtinCode = schema.BuiltinOperator.DEQUANTIZE
    oc.deprecatedBuiltinCode = schema.BuiltinOperator.DEQUANTIZE
    oc.version = 1
    model.operatorCodes.append(oc)
    deq_idx = len(model.operatorCodes) - 1
    print('added DEQUANTIZE opcode idx', deq_idx)

  changed = 0
  for sig in model.signatureDefs:
    key = sig.signatureKey.decode() if isinstance(sig.signatureKey, bytes) else sig.signatureKey
    sg = model.subgraphs[sig.subgraphIndex]
    for so in sig.outputs:
      t = sg.tensors[so.tensorIndex]
      if t.type != schema.TensorType.INT16:
        continue
      name = t.name.decode() if isinstance(t.name, bytes) else t.name
      nt = schema.TensorT()
      nt.shape = list(t.shape) if t.shape is not None else None
      nt.shapeSignature = (list(t.shapeSignature)
                           if t.shapeSignature is not None else None)
      nt.type = schema.TensorType.FLOAT32
      nt.buffer = 0
      nt.isVariable = False
      nt.name = (name + '_dequant').encode()
      new_idx = len(sg.tensors)
      sg.tensors.append(nt)

      op = schema.OperatorT()
      op.opcodeIndex = deq_idx
      op.inputs = [so.tensorIndex]
      op.outputs = [new_idx]
      op.builtinOptionsType = schema.BuiltinOptions.NONE
      sg.operators.append(op)

      old_idx = so.tensorIndex
      if sg.outputs is not None:
        sg.outputs = [new_idx if x == old_idx else x for x in sg.outputs]
      so.tensorIndex = new_idx
      changed += 1
      if changed <= 3:
        print('  sig %s out %s: %s INT16 -> %d FLOAT32 (op %d)' %
              (key, so.name.decode() if isinstance(so.name, bytes) else so.name,
               name, new_idx, len(sg.operators) - 1))
  print('fixed %d signature outputs' % changed, flush=True)
  t1 = time.time()
  write_model_fast(model, out)
  print('wrote %s (%d bytes) %.1fs' %
        (out, os.path.getsize(out), time.time() - t1), flush=True)


if __name__ == '__main__':
  main()
