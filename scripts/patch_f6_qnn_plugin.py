#!/usr/bin/env python3
# Copyright 2026 TigranAko
# SPDX-License-Identifier: Apache-2.0
"""Patch the LiteRT 2.5.0 Qualcomm compiler plugin for SM8635/Poco F6.

The plugin's `BuildDynamicUpdateSliceOp` implements a Gemma2-only lowering
that assumes the KV-cache time axis is dim 1. Gemma3 models use dim 2 for K
(`[1, 1, 1280, 256]`) and dim 3 for V (`[1, 1, 256, 1280]`), so on SM8635 the
decode graph either broadcasts the single-token update over every KV position
or fails QNN validation and falls back to CPU (`QNN error 3110`). The result is
a corrupted KV cache and broken NPU chat.

Rejecting `DynamicUpdateSlice` makes the plugin leave DUS on the TFLite CPU
kernel, which updates only the requested KV position and is correct for any
model layout. On Gemma3-1B SRQ this yields 53 QNN contexts (instead of a
broken single decode context) and matches CPU output.

The patch is a single aarch64 instruction at file/VA 0x5d610 in
`libLiteRtCompilerPlugin_Qualcomm.so` (LiteRT NPU runtime 2.5.0):

    original: b.ne 0x5d724   (rank equality check)
    patched:  b    0x5d724   (always take the DUS error path)

The script verifies the exact input SHA-256 and instruction before patching,
and verifies the exact patched SHA-256 afterwards.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

PLUGIN_SIZE = 969_880
ORIGINAL_SHA256 = "bf201f63d202f0a162ea4e8526691b18b67f7e1b657cdb33215925bd2d5b5b98"
PATCHED_SHA256 = "cfed95f0700a948d7c5b059548258d04fd37f969830413960323dd8be5bd47d0"
PATCH_OFFSET = 0x5D610
ORIGINAL_INSN = bytes.fromhex("a1080054")  # b.ne 0x5d724
PATCHED_INSN = bytes.fromhex("45000014")  # b 0x5d724


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def patch_plugin(data: bytes) -> bytes:
    if len(data) != PLUGIN_SIZE:
        fail(f"unexpected plugin size {len(data)} (expected {PLUGIN_SIZE})")
    actual = sha256_bytes(data)
    if actual != ORIGINAL_SHA256:
        fail(
            f"unexpected plugin SHA-256 {actual}; refusing to patch an unknown build"
        )
    if data[PATCH_OFFSET : PATCH_OFFSET + 4] != ORIGINAL_INSN:
        fail(
            "DUS check site does not contain the expected instruction: "
            f"{data[PATCH_OFFSET:PATCH_OFFSET + 4].hex()}"
        )
    patched = bytearray(data)
    patched[PATCH_OFFSET : PATCH_OFFSET + 4] = PATCHED_INSN
    result = bytes(patched)
    actual_patched = sha256_bytes(result)
    if actual_patched != PATCHED_SHA256:
        fail(
            f"patched plugin SHA-256 mismatch: {actual_patched} "
            f"(expected {PATCHED_SHA256})"
        )
    return result


def main() -> None:
    if len(sys.argv) != 2:
        fail("usage: patch_f6_qnn_plugin.py <libLiteRtCompilerPlugin_Qualcomm.so>")
    path = Path(sys.argv[1])
    if not path.is_file():
        fail(f"plugin not found: {path}")
    data = path.read_bytes()
    patched = patch_plugin(data)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(patched)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(
        f"  patched {path}: DynamicUpdateSlice reject at 0x{PATCH_OFFSET:x}, "
        f"sha256={sha256_bytes(patched)}"
    )


if __name__ == "__main__":
    main()
