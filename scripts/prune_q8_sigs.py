#!/usr/bin/env python3
"""Keep only selected signatures and their reachable decomposition subgraphs."""
import sys, time, resource
from litert_quantizer.utils import tfl_flatbuffer_utils as F
from ai_edge_litert.schema_py_generated import StableHLOCompositeOptionsT

src, dst = sys.argv[1], sys.argv[2]
keep_sigs = set(sys.argv[3:]) or {'decode', 'prefill_128'}
t0 = time.time()
m = F.read_model(src)
print('loaded %.1fs rss=%dMB' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024), flush=True)

def sig_key(s):
    k = s.signatureKey
    return k.decode() if isinstance(k, (bytes, bytearray)) else k

keep_sig_defs = [s for s in m.signatureDefs if sig_key(s) in keep_sigs]
print('keep sigs', [(sig_key(s), s.subgraphIndex) for s in keep_sig_defs], flush=True)

reachable = []
seen = set()
stack = [s.subgraphIndex for s in keep_sig_defs]
while stack:
    idx = stack.pop()
    if idx in seen:
        continue
    seen.add(idx)
    reachable.append(idx)
    sg = m.subgraphs[idx]
    for op in sg.operators:
        bo = op.builtinOptions2
        if isinstance(bo, StableHLOCompositeOptionsT):
            dec = bo.decompositionSubgraphIndex
            if dec is not None and dec >= 0 and dec not in seen:
                stack.append(dec)
reachable.sort()
print('reachable subgraphs', len(reachable), 'of', len(m.subgraphs), flush=True)
remap = {old: new for new, old in enumerate(reachable)}

new_subgraphs = [m.subgraphs[i] for i in reachable]
for new_idx, old_idx in enumerate(reachable):
    sg = new_subgraphs[new_idx]
    for op in sg.operators:
        bo = op.builtinOptions2
        if isinstance(bo, StableHLOCompositeOptionsT):
            dec = bo.decompositionSubgraphIndex
            if dec is not None and dec >= 0:
                bo.decompositionSubgraphIndex = remap[dec]
for s in keep_sig_defs:
    s.subgraphIndex = remap[s.subgraphIndex]
m.subgraphs = new_subgraphs
m.signatureDefs = keep_sig_defs

t1 = time.time()
F.write_model(m, dst)
print('wrote %s %.1fs size=%d rss=%dMB' % (dst, time.time()-t1, __import__('os').path.getsize(dst), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024), flush=True)
