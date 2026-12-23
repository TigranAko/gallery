#!/usr/bin/env python3
"""Fast TFLite FlatBuffer object read/write for ~1 GB models.

ai_edge_litert's flatbuffer_utils.write_model packs every buffer byte-by-byte
through Python flatbuffers and takes ~12 minutes for a 1 GB model. This mirrors
litert_quantizer.model_modifier's external-buffer serializer: serialize only
the metadata flatbuffer, then append large buffers aligned to 16 bytes and patch
their offset/size fields.
"""
import os
import time

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils


MIN_INLINE_BUFFER = 1024


def _round_up_16(x):
  return (x + 15) & ~15


def read_model(path):
  return flatbuffer_utils.read_model(path)


def _as_uint8_view(d):
  if isinstance(d, np.ndarray):
    return memoryview(np.ascontiguousarray(np.ravel(d)).view(np.uint8))
  if isinstance(d, (bytes, bytearray, memoryview)):
    return memoryview(d).cast('B')
  return memoryview(np.array(d, dtype=np.uint8))


def write_model_fast(model, path):
  t0 = time.time()
  packed = {}
  for bid, buf in enumerate(model.buffers):
    d = buf.data
    if d is None:
      continue
    mv = _as_uint8_view(d)
    if len(mv) < MIN_INLINE_BUFFER:
      continue
    packed[bid] = mv
  total_packed = sum(_round_up_16(len(mv)) for mv in packed.values())
  for bid, buf in enumerate(model.buffers):
    if bid in packed:
      buf.data = None
      buf.offset = 1
      buf.size = 1
  meta = flatbuffer_utils.convert_object_to_bytearray(model)
  data_off = _round_up_16(len(meta))
  out = bytearray(data_off + total_packed)
  out[:len(meta)] = meta
  root = schema.Model.GetRootAs(out, 0)
  off = data_off
  for bid, mv in packed.items():
    n = len(mv)
    buf = model.buffers[bid]
    buf.offset = off
    buf.size = n
    flatbuffer_utils.update_packed_buffer(root.Buffers(bid), offset=off, size=n)
    out[off:off + n] = mv
    off = _round_up_16(off + n)
  with open(path, 'wb') as f:
    f.write(out)
  print('fast-wrote %s (%d bytes, meta=%d, buffers=%d) %.1fs' %
        (path, len(out), len(meta), len(packed), time.time() - t0), flush=True)
