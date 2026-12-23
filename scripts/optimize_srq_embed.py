#!/usr/bin/env python3
"""Remove the leading RESHAPE and make EMBEDDING_LOOKUP the first op.

In the SRQ Gemma3-1B TFLite, op 0 is a RESHAPE that flattens the token input
([1,1] or [1,128] -> [1] / [128]) before the CPU EMBEDDING_LOOKUP.  The QNN
compiler plugin puts that RESHAPE into its own partition, so each subgraph has
one extra QNN context (decode 28, prefill 27 = 55 total), one above the ~54
unique-context limit observed on SM8635.  Feeding the raw token tensor directly
to EMBEDDING_LOOKUP (changing the token input shape to rank 1, as in the
working FC16-opt model) removes that partition: 27 + 26 = 53 contexts.
"""
import os
import sys
import time

from ai_edge_litert import schema_py_generated as schema
import fast_tflite


def bcode(m, op):
    oc = m.operatorCodes[op.opcodeIndex]
    return max(int(oc.builtinCode or 0), int(oc.deprecatedBuiltinCode or 0))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    t0 = time.time()
    m = fast_tflite.read_model(src)
    print('read %.1fs' % (time.time() - t0), flush=True)
    for si in (0, 1):
        sg = m.subgraphs[si]
        ops = sg.operators
        emb_i = next((i for i, op in enumerate(ops)
                      if bcode(m, op) == schema.BuiltinOperator.EMBEDDING_LOOKUP), None)
        assert emb_i is not None, f'sg{si}: no embedding lookup'
        emb = ops[emb_i]
        idx_ti = emb.inputs[0]
        prod_i = None
        for j, op in enumerate(ops):
            if idx_ti in op.outputs:
                prod_i = j
                break
        assert prod_i is not None, f'sg{si}: embedding input producer not found'
        prod = ops[prod_i]
        assert bcode(m, prod) == schema.BuiltinOperator.RESHAPE, (
            f'sg{si}: expected RESHAPE producer, got {bcode(m, prod)} at {prod_i}')
        tok_ti = prod.inputs[0]
        # Verify this reshape output has only the embedding consumer.
        consumers = [j for j, op in enumerate(ops)
                     if j not in (prod_i, emb_i) and idx_ti in op.inputs]
        assert not consumers, (si, consumers)
        emb_in_shape = list(sg.tensors[idx_ti].shape)
        tok_shape = list(sg.tensors[tok_ti].shape)
        assert tok_shape[0] == 1 and emb_in_shape == [tok_shape[-1]], (
            si, tok_shape, emb_in_shape)
        emb.inputs[0] = tok_ti
        sg.tensors[tok_ti].shape = emb_in_shape
        if sg.tensors[tok_ti].shapeSignature is not None:
            sg.tensors[tok_ti].shapeSignature = list(emb_in_shape)
        ops.pop(prod_i)
        assert ops[0] is emb or bcode(m, ops[0]) == schema.BuiltinOperator.EMBEDDING_LOOKUP
        print(f'sg{si}: removed RESHAPE op{prod_i}, embedding now op0, '
              f'tokens shape {tok_shape} -> {emb_in_shape}, ops={len(ops)}', flush=True)
    t1 = time.time()
    fast_tflite.write_model_fast(m, dst)
    print('done %.1fs -> %s (%d bytes)' % (time.time() - t1, dst, os.path.getsize(dst)))


if __name__ == '__main__':
    main()
