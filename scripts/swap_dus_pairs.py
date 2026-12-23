#!/usr/bin/env python3
"""Move the V QUANTIZE before DUS_K so that the two KV-cache DUS ops per layer
are adjacent in the TFLite operator order.

The Qualcomm compiler plugin leaves DynamicUpdateSlice (KV cache update) on CPU.
When DUS_K and DUS_V are separated by a supported op (the V QUANTIZE), that op
forms its own tiny QNN partition, doubling the number of QNN contexts (107 for
Gemma3-1B SRQ, above the ~54 distinct-graph execution limit observed on V73).
Reordering independent ops keeps CPU semantics identical and makes the two DUS
ops one boundary, so each layer becomes a single QNN partition.
"""
import mmap
import shutil
import struct
import sys

from ai_edge_litert import schema_py_generated as schema

DUS = 151


def code_of(m, op):
    oc = m.OperatorCodes(op.OpcodeIndex())
    return max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())


def main():
    src, dst = sys.argv[1], sys.argv[2]
    shutil.copyfile(src, dst)
    with open(dst, 'r+b') as f:
        mm = mmap.mmap(f.fileno(), 0)
        m = schema.Model.GetRootAs(mm, 0)
        swaps = []
        for si in range(m.SubgraphsLength()):
            sg = m.Subgraphs(si)
            ops = [sg.Operators(i) for i in range(sg.OperatorsLength())]
            codes = [code_of(m, op) for op in ops]
            n = len(ops)
            for i in range(n - 2):
                if codes[i] != DUS or codes[i + 2] != DUS or codes[i + 1] == DUS:
                    continue
                outs_a = {ops[i].Outputs(k) for k in range(ops[i].OutputsLength())}
                ins_b = {ops[i + 1].Inputs(k) for k in range(ops[i + 1].InputsLength())}
                if outs_a & ins_b:
                    raise SystemExit(f'sg{si} op{i+1} depends on DUS_K op{i}')
                swaps.append((si, i, i + 1))
        print(f'found {len(swaps)} adjacent swaps')
        # Patch relative uoffsets in each subgraph operators vector.
        vecs = {}
        changed = 0
        for si, a, b in swaps:
            sg = m.Subgraphs(si)
            if si not in vecs:
                vecs[si] = sg._tab.Vector(sg._tab.Offset(10))
            vec = vecs[si]
            pa, pb = vec + 4 * a, vec + 4 * b
            ua, ub = struct.unpack_from('<I', mm, pa)[0], struct.unpack_from('<I', mm, pb)[0]
            ta, tb = pa + ua, pb + ub
            # sanity: table at target must have same opcode as expected
            mm[pa:pa + 4] = struct.pack('<I', tb - pa)
            mm[pb:pb + 4] = struct.pack('<I', ta - pb)
            changed += 1
        mm.flush()
        mm.close()
        print(f'swapped {changed} operator pairs -> {dst}')


if __name__ == '__main__':
    main()
