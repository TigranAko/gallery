#!/usr/bin/env python3
# Copyright 2026 TigranAko
# SPDX-License-Identifier: Apache-2.0
"""Trim oversized prefill signatures and shrink the KV cache in a LiteRT-LM model.

SM8635 (Poco F6) has a Hexagon V73 NPU with 4 MB VTCM, while the generic
Gemma3-1B int4 LiteRT-LM model is built for an 8 MB VTCM part.  Its 4096-token
KV cache is two 4 MB FLOAT32 tensors per attention block; QNN's TCM migration
tries to keep both in VTCM and fails with:

    Operator named q::*InputSlice ... Requires 8388608 bytes
    Graph prepare failed during optimization with err: 17, Fatal Optimize

The model also carries prefill signatures up to 2560 tokens whose input
embedding slice cannot be tiled into 4 MB VTCM.

This script patches the FlatBuffer in place (no size change):

* drops prefill signatures above --max-prefill and clears all but the first
  operator of the now-unreachable subgraphs.  A fully empty operator vector
  makes LiteRT's JIT reserializer crash, so one harmless RESHAPE is kept;
* rewrites every 4096 dimension in tensor shapes, shape signatures and
  int32/int64 constant tensors to --kv-size, so the KV cache, masks,
  attention scores, RESHAPE targets and the position constants all agree on
  the smaller cache.

It works on the generic `gemma3-1b-it-int4-ekv4096.litertlm` model, and on any
LiteRT-LM file with a single TFLite prefill/decode section.
"""

from __future__ import annotations

import argparse
import hashlib
import mmap
import os
import re
import shutil
import struct
import sys

TFLITE_IDENTIFIER = b"TFL3"

# Model table field indices from tflite_schema.fbs.
MODEL_SUBGRAPHS = 2
MODEL_BUFFERS = 4
MODEL_SIGNATURE_DEFS = 7
SIGNATURE_DEF_KEY = 2
SIGNATURE_DEF_SUBGRAPH_INDEX = 4
SUBGRAPH_OPERATORS = 3

# Tensor table field indices from tflite_schema.fbs.
TENSOR_SHAPE = 0
TENSOR_TYPE = 1
TENSOR_BUFFER = 2
TENSOR_SHAPE_SIGNATURE = 7

# Buffer table field indices from tflite_schema.fbs.
BUFFER_DATA = 0
BUFFER_OFFSET = 1
BUFFER_SIZE = 2

TENSOR_TYPE_INT32 = 2
TENSOR_TYPE_INT64 = 4


def u16(data, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def u32(data, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def i32(data, offset: int) -> int:
    return struct.unpack_from("<i", data, offset)[0]


def u64(data, offset: int) -> int:
    return struct.unpack_from("<Q", data, offset)[0]


def table_field(data, table: int, field: int) -> int:
    """Returns the absolute field offset inside a FlatBuffer table, or 0."""
    vtable = table - i32(data, table)
    vtable_size = u16(data, vtable)
    if 4 + field * 2 >= vtable_size:
        return 0
    return u16(data, vtable + 4 + field * 2)


def table_string(data, table: int, field: int) -> str | None:
    offset = table_field(data, table, field)
    if not offset:
        return None
    string_pos = table + offset
    string_pos += u32(data, string_pos)
    length = u32(data, string_pos)
    return data[string_pos + 4 : string_pos + 4 + length].decode("utf-8")


def table_vector(data, table: int, field: int) -> tuple[int, int] | None:
    offset = table_field(data, table, field)
    if not offset:
        return None
    vector_pos = table + offset
    vector_pos += u32(data, vector_pos)
    return vector_pos, u32(data, vector_pos)


def vector_element(data, vector: int, index: int) -> int:
    element_pos = vector + 4 + index * 4
    return element_pos + u32(data, element_pos)


def find_model(data, start: int = 0) -> tuple[int, int, int]:
    """Finds the TFLite model with prefill signatures inside a LiteRT-LM file.

    Returns the root Model table, the FlatBuffer base (needed to resolve
    external buffers) and the number of signature definitions.
    """
    position = start
    while True:
        identifier = data.find(TFLITE_IDENTIFIER, position)
        if identifier < 0:
            raise SystemExit("no TFLite model with prefill signatures found")
        # The identifier is at offset 4 of the FlatBuffer; the first four bytes
        # hold a relative offset to the root Model table.
        model = identifier - 4
        try:
            root = model + u32(data, model)
            subgraphs = table_vector(data, root, MODEL_SUBGRAPHS)
            signatures = table_vector(data, root, MODEL_SIGNATURE_DEFS)
        except (struct.error, IndexError):
            subgraphs = signatures = None
        if subgraphs and signatures:
            keys = []
            for index in range(signatures[1]):
                definition = vector_element(data, signatures[0], index)
                keys.append(table_string(data, definition, SIGNATURE_DEF_KEY))
            if any(key and key.startswith("prefill_") for key in keys):
                return root, model, signatures[1]
        position = identifier + 4


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patch_shape_vector(data, vector: int, old: int, new: int) -> int:
    """Rewrites every int32 equal to `old` in a shape vector; returns count."""
    count = 0
    for index in range(u32(data, vector)):
        element = vector + 4 + index * 4
        if i32(data, element) == old:
            struct.pack_into("<i", data, element, new)
            count += 1
    return count


def shrink_shapes(data, model: int, old: int, new: int) -> int:
    subgraphs = table_vector(data, model, MODEL_SUBGRAPHS)
    assert subgraphs is not None
    changed = 0
    for index in range(subgraphs[1]):
        subgraph = vector_element(data, subgraphs[0], index)
        tensors = table_vector(data, subgraph, 0)
        if not tensors:
            continue
        for tensor_index in range(tensors[1]):
            tensor = vector_element(data, tensors[0], tensor_index)
            for field in (TENSOR_SHAPE, TENSOR_SHAPE_SIGNATURE):
                vector = table_vector(data, tensor, field)
                if vector:
                    changed += patch_shape_vector(data, vector[0], old, new)
    return changed


def buffer_bytes(data, buffers, base: int, index: int) -> tuple[int, int] | None:
    """Returns the absolute position and size of a Buffer's raw bytes."""
    if not buffers or index >= buffers[1]:
        return None
    buffer = vector_element(data, buffers[0], index)
    vector = table_vector(data, buffer, BUFFER_DATA)
    if vector:
        return vector[0] + 4, vector[1]
    size_field = table_field(data, buffer, BUFFER_SIZE)
    size = u64(data, buffer + size_field) if size_field else 0
    if not size:
        return None
    offset_field = table_field(data, buffer, BUFFER_OFFSET)
    offset = u64(data, buffer + offset_field) if offset_field else 0
    return base + offset, size


def shrink_constants(data, model: int, base: int, old: int, new: int) -> int:
    """Rewrites old dimensions inside int32/int64 constant tensors.

    The converter stores the target shapes of RESHAPE and similar ops as
    constant tensors (for example [1, 1, 32, 4096]).  Updating tensor shapes
    without updating these values leaves the graph inconsistent.
    """
    subgraphs = table_vector(data, model, MODEL_SUBGRAPHS)
    assert subgraphs is not None
    buffers = table_vector(data, model, MODEL_BUFFERS)
    changed = 0
    for index in range(subgraphs[1]):
        subgraph = vector_element(data, subgraphs[0], index)
        tensors = table_vector(data, subgraph, 0)
        if not tensors:
            continue
        for tensor_index in range(tensors[1]):
            tensor = vector_element(data, tensors[0], tensor_index)
            type_field = table_field(data, tensor, TENSOR_TYPE)
            if not type_field:
                continue
            tensor_type = data[tensor + type_field]
            if tensor_type == TENSOR_TYPE_INT32:
                fmt, width = "<i", 4
            elif tensor_type == TENSOR_TYPE_INT64:
                fmt, width = "<q", 8
            else:
                continue
            buffer_field = table_field(data, tensor, TENSOR_BUFFER)
            buffer_index = u32(data, tensor + buffer_field) if buffer_field else 0
            region = buffer_bytes(data, buffers, base, buffer_index)
            if not region:
                continue
            start, length = region
            for element in range(length // width):
                position = start + element * width
                if struct.unpack_from(fmt, data, position)[0] == old:
                    struct.pack_into(fmt, data, position, new)
                    changed += 1
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="source .litertlm file")
    parser.add_argument("output", help="patched .litertlm file")
    parser.add_argument(
        "--max-prefill",
        type=int,
        default=512,
        help="keep prefill signatures up to this length (default: 512)",
    )
    parser.add_argument(
        "--min-prefill",
        type=int,
        default=0,
        help=(
            "drop prefill signatures below this length (default: 0 keeps all). "
            "Use 128 to keep only the chunked-prefill signature, which also "
            "reduces the number of graphs grouped into one QNN context."
        ),
    )
    parser.add_argument(
        "--kv-size",
        type=int,
        default=1024,
        help="new KV cache length in tokens (default: 1024)",
    )
    parser.add_argument(
        "--keep-ops",
        type=int,
        default=1,
        help=(
            "leading operators to keep in dropped prefill subgraphs "
            "(default: 1). LiteRT's JIT reserializer dereferences the operator "
            "vector of every subgraph and crashes on fully empty ones."
        ),
    )
    args = parser.parse_args()

    if os.path.abspath(args.input) == os.path.abspath(args.output):
        raise SystemExit("input and output must be different files")

    shutil.copyfile(args.input, args.output)
    with open(args.output, "r+b") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE)
        model, base, signature_count = find_model(data)
        signatures = table_vector(data, model, MODEL_SIGNATURE_DEFS)
        assert signatures is not None
        signature_vector = signatures[0]

        kept_definitions: list[int] = []
        dropped: list[str] = []
        dropped_subgraphs: set[int] = set()
        for index in range(signature_count):
            definition = vector_element(data, signature_vector, index)
            key = table_string(data, definition, SIGNATURE_DEF_KEY) or ""
            match = re.fullmatch(r"prefill_(\d+)", key)
            if match and (
                int(match.group(1)) > args.max_prefill
                or int(match.group(1)) < args.min_prefill
            ):
                dropped.append(key)
                subgraph_offset = table_field(
                    data, definition, SIGNATURE_DEF_SUBGRAPH_INDEX
                )
                if subgraph_offset:
                    dropped_subgraphs.add(u32(data, definition + subgraph_offset))
            else:
                kept_definitions.append(definition)

        if dropped:
            struct.pack_into("<I", data, signature_vector, len(kept_definitions))
            for index, definition in enumerate(kept_definitions):
                element_pos = signature_vector + 4 + index * 4
                struct.pack_into("<I", data, element_pos, definition - element_pos)

            subgraphs = table_vector(data, model, MODEL_SUBGRAPHS)
            assert subgraphs is not None
            for subgraph_index in sorted(dropped_subgraphs):
                if subgraph_index >= subgraphs[1]:
                    continue
                subgraph = vector_element(data, subgraphs[0], subgraph_index)
                operators = table_vector(data, subgraph, SUBGRAPH_OPERATORS)
                if operators and operators[1]:
                    kept = min(args.keep_ops, operators[1])
                    struct.pack_into("<I", data, operators[0], kept)
                    print(
                        f"cleared subgraph {subgraph_index} operators "
                        f"({operators[1]} -> {kept} ops)"
                    )

        changed = changed_values = 0
        if args.kv_size:
            changed = shrink_shapes(data, model, 4096, args.kv_size)
            changed_values = shrink_constants(
                data, model, base, 4096, args.kv_size
            )

        data.flush()
        data.close()

    if dropped:
        print(f"dropped prefill signatures: {', '.join(dropped)}")
    print(f"kept {len(kept_definitions)} signatures")
    print(f"rewrote {changed} shape dimensions 4096 -> {args.kv_size}")
    print(f"rewrote {changed_values} constant values 4096 -> {args.kv_size}")
    print(f"output: {args.output}")
    print(f"size:   {os.path.getsize(args.output)}")
    print(f"sha256: {sha256_file(args.output)}")


if __name__ == "__main__":
    sys.exit(main())
