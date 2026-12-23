#!/usr/bin/env python3
# Copyright 2026 TigranAko
# SPDX-License-Identifier: Apache-2.0
"""Repack the public Gemma3-1B q8 .task model into a LiteRT-LM .litertlm file.

The ModelScope mirror of litert-community/Gemma3-1B-IT publishes the MediaPipe
``Gemma3-1B-IT_multi-prefill-seq_q8_ekv1280.task`` archive, but Gallery loads
``.litertlm`` files.  The .task is a ZIP with a four byte prefix and contains:

* ``TF_LITE_PREFILL_DECODE`` - the 1.05 GB int8 TFLite prefill/decode graph
* ``TOKENIZER_MODEL``        - the Gemma3 SentencePiece tokenizer
* ``METADATA``               - MediaPipe LlmParameters metadata

This script extracts the TFLite graph and tokenizer and packs them together with
the LlmMetadata proto from the official Gemma3-1B-IT LiteRT-LM model.  The
output is the model that Gallery's generic NPU compiler-plugin (JIT) path loads
on SM8550/SM8635.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

TASK_NAME = "Gemma3-1B-IT_multi-prefill-seq_q8_ekv1280.task"
TFLITE_ENTRY = "TF_LITE_PREFILL_DECODE"
TOKENIZER_ENTRY = "TOKENIZER_MODEL"

HERE = os.path.dirname(os.path.abspath(__file__))
METADATA_PATH = os.path.join(
    HERE, "f6_model", "Gemma3-1B-IT-LlmMetadataProto.pbtext"
)


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def parse_zip_with_prefix(path: str) -> dict[str, tuple[int, int, int, int, int]]:
    """Returns entry name -> (data_offset, compressed_size, size, method, crc32)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        read_size = min(size, 66_000)
        f.seek(size - read_size)
        tail = f.read(read_size)
    eocd_index = tail.rfind(b"PK\x05\x06")
    if eocd_index < 0:
        fail("no ZIP end-of-central-directory record found")
    eocd_abs = size - len(tail) + eocd_index
    eocd = tail[eocd_index : eocd_index + 22]
    _, _, cd_size, cd_offset, _ = struct.unpack_from("<HHIIH", eocd, 8)

    entries: dict[str, tuple[int, int, int, int, int]] = {}
    with open(path, "rb") as f:
        f.seek(cd_offset)
        cd = f.read(cd_size)
    pos = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            fail(f"bad central-directory signature at offset {pos}")
        (
            _sig,
            _ver_made,
            _ver_need,
            _flags,
            method,
            _mtime,
            _mdate,
            crc,
            csize,
            usize,
            fnlen,
            extralen,
            commentlen,
            _disk,
            _internal,
            _external,
            local_off,
        ) = struct.unpack_from("<IHHHHHHIIIHHHHHII", cd, pos)
        name = cd[pos + 46 : pos + 46 + fnlen].decode("utf-8")
        with open(path, "rb") as f:
            f.seek(local_off)
            local = f.read(30)
        if local[:4] != b"PK\x03\x04":
            fail(f"bad local header for {name}")
        local_fnlen, local_extralen = struct.unpack_from("<HH", local, 26)
        data_offset = local_off + 30 + local_fnlen + local_extralen
        entries[name] = (data_offset, csize, usize, method, crc)
        pos += 46 + fnlen + extralen + commentlen
    return entries


def extract_entry(
    src: str,
    entry: tuple[int, int, int, int, int],
    dest: str,
    expected_name: str,
) -> None:
    data_offset, csize, usize, method, expected_crc = entry
    crc = 0
    written = 0
    with open(src, "rb") as f, open(dest, "wb") as out:
        f.seek(data_offset)
        remaining = csize
        if method == 0:
            while remaining:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    fail(f"unexpected EOF in {expected_name}")
                out.write(chunk)
                crc = zlib.crc32(chunk, crc)
                written += len(chunk)
                remaining -= len(chunk)
        elif method == 8:
            decompressor = zlib.decompressobj(-15)
            while remaining:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    fail(f"unexpected EOF in {expected_name}")
                inflated = decompressor.decompress(chunk)
                out.write(inflated)
                crc = zlib.crc32(inflated, crc)
                written += len(chunk)
                remaining -= len(chunk)
        else:
            fail(f"unsupported ZIP compression method {method} for {expected_name}")
    if written != csize:
        fail(f"short read for {expected_name}")
    actual_size = os.path.getsize(dest)
    if actual_size != usize:
        fail(f"size mismatch for {expected_name}: {actual_size} != {usize}")
    if method == 0 and (crc & 0xFFFFFFFF) != expected_crc:
        fail(f"CRC mismatch for {expected_name}")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help=f"path to {TASK_NAME}")
    parser.add_argument("output", help="path to the output .litertlm")
    parser.add_argument(
        "--work-dir",
        default=None,
        help="temporary directory (default: create one next to the output)",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="keep extracted files for debugging",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.task):
        fail(f"task file not found: {args.task}")
    if not os.path.isfile(METADATA_PATH):
        fail(f"LlmMetadata proto not found: {METADATA_PATH}")

    output_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    os.makedirs(output_dir, exist_ok=True)
    work_dir = args.work_dir
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="f6-q8-pack-", dir=output_dir)
    else:
        os.makedirs(work_dir, exist_ok=True)

    try:
        entries = parse_zip_with_prefix(args.task)
        for required in (TFLITE_ENTRY, TOKENIZER_ENTRY):
            if required not in entries:
                fail(f"{required} is missing from {args.task}")

        tflite_path = os.path.join(work_dir, "q8.tflite")
        tokenizer_path = os.path.join(work_dir, "tokenizer.model")
        metadata_copy = os.path.join(work_dir, "LlmMetadataProto.pbtext")
        print(f"extracting {TFLITE_ENTRY} ...", flush=True)
        extract_entry(args.task, entries[TFLITE_ENTRY], tflite_path, TFLITE_ENTRY)
        print(f"extracting {TOKENIZER_ENTRY} ...", flush=True)
        extract_entry(
            args.task, entries[TOKENIZER_ENTRY], tokenizer_path, TOKENIZER_ENTRY
        )
        shutil.copyfile(METADATA_PATH, metadata_copy)

        toml_path = os.path.join(work_dir, "model.toml")
        with open(toml_path, "w", encoding="utf-8") as f:
            f.write(
                """[system_metadata]
entries = [
  { key = "author", value_type = "String", value = "The ODML Authors" },
]

[[section]]
section_type = "LlmMetadata"
data_path = "LlmMetadataProto.pbtext"

[[section]]
section_type = "SP_Tokenizer"
data_path = "tokenizer.model"

[[section]]
model_type = "TF_LITE_PREFILL_DECODE"
section_type = "TFLiteModel"
data_path = "q8.tflite"
"""
            )

        builder = shutil.which("litert-lm-builder")
        if builder is None:
            fail("litert-lm-builder is not installed (pip install litert-lm-builder)")
        print(f"packing with {builder} ...", flush=True)
        subprocess.run(
            [
                builder,
                "toml",
                "--path",
                toml_path,
                "output",
                "--path",
                os.path.abspath(args.output),
                "--weights-in-model-graph=true",
            ],
            check=True,
        )

        size = os.path.getsize(args.output)
        if size < 1_000_000_000:
            fail(f"unexpectedly small output: {size} bytes")
        print(f"output: {args.output}", flush=True)
        print(f"size:   {size}", flush=True)
        print(f"sha256: {sha256_file(args.output)}", flush=True)
    finally:
        if not args.keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
