#!/usr/bin/env python3
# Copyright 2026 TigranAko
# SPDX-License-Identifier: Apache-2.0
"""Patch LiteRT-LM 0.21.0 Android JNI to actually load the NPU compiler plugin.

LiteRT-LM 0.21.0's Android JNI `nativeCreateEngine` passes the app's
nativeLibraryDir to `SetLitertDispatchLibDir(...)`, but never calls
`SetLitertCompilerLibDir(...)`. LiteRT only JIT-compiles NPU graphs when a
compiler plugin library directory is set; otherwise models without embedded
QNN bytecode silently run on the CPU.

The C++ `PopulateNpuOptions` code already has a fallback that reuses the
dispatch library directory as the compiler plugin directory, but only when the
directory contains NVIDIA's TensorRT dispatch library. We NOP out that single
conditional branch so the fallback always runs when a dispatch library
directory is set. On Poco F6 it then loads `libLiteRtCompilerPlugin_Qualcomm.so`
from nativeLibraryDir, alongside the dispatch/QNN libraries that are already
there.

The patch checks the exact AAR SHA-256 and the exact instruction encoding before
and after patching, and refuses to touch any other LiteRT-LM build. The patched
AAR is installed into a local Maven repository that Gradle resolves before
Google Maven.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

AAR_SHA256 = "d1a875b6087d9eacbc9bc08a8e516f3a4165184ab65b0a31cb4dfc22f086650b"
GROUP = "com.google.ai.edge.litertlm"
ARTIFACT = "litertlm-android"
VERSION = "0.21.0"
AAR_NAME = f"{ARTIFACT}-{VERSION}.aar"
POM_NAME = f"{ARTIFACT}-{VERSION}.pom"
JNI_ENTRY = "jni/arm64-v8a/liblitertlm_jni.so"
JNI_SIZE = 10_005_600
JNI_ORIGINAL_SHA256 = (
    "4180e9a025a2e527d0fa4e3f81a43127e6b3645e4e3f2bd591e0c2efc368d189"
)
JNI_PATCHED_SHA256 = (
    "2ea5629b44237769c11d23e4db0b03418aab0ee2ed42d1f9b91a64e953d9c82a"
)
# aarch64 `tbz w0, #0x0, 0x5eb484` at file/VA 0x5eb414 in .text (LOAD #0).
PATCH_OFFSET = 0x5EB414
ORIGINAL_INSN = bytes.fromhex("80030036")
PATCHED_INSN = bytes.fromhex("1f2003d5")  # NOP


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def patch_jni(data: bytes) -> bytes:
    if len(data) != JNI_SIZE:
        fail(f"unexpected liblitertlm_jni.so size {len(data)} (expected {JNI_SIZE})")
    actual = sha256_bytes(data)
    if actual != JNI_ORIGINAL_SHA256:
        fail(
            f"unexpected liblitertlm_jni.so SHA-256 {actual}; "
            "refusing to patch an unknown build"
        )
    if data[PATCH_OFFSET : PATCH_OFFSET + 4] != ORIGINAL_INSN:
        fail(
            "patch site does not contain the expected instruction: "
            f"{data[PATCH_OFFSET:PATCH_OFFSET + 4].hex()}"
        )
    patched = bytearray(data)
    patched[PATCH_OFFSET : PATCH_OFFSET + 4] = PATCHED_INSN
    result = bytes(patched)
    actual_patched = sha256_bytes(result)
    if actual_patched != JNI_PATCHED_SHA256:
        fail(
            f"patched liblitertlm_jni.so SHA-256 mismatch: {actual_patched} "
            f"(expected {JNI_PATCHED_SHA256})"
        )
    return result


def main() -> None:
    if len(sys.argv) != 4:
        fail(
            "usage: patch_f6_litertlm_jni.py <litertlm-android-0.21.0.aar> "
            "<litertlm-android-0.21.0.pom> <output-maven-repo>"
        )
    src_aar = Path(sys.argv[1])
    src_pom = Path(sys.argv[2])
    repo = Path(sys.argv[3])

    if not src_aar.is_file():
        fail(f"AAR not found: {src_aar}")
    if not src_pom.is_file():
        fail(f"POM not found: {src_pom}")
    aar_sha = sha256_bytes(src_aar.read_bytes())
    if aar_sha != AAR_SHA256:
        fail(f"unexpected source AAR SHA-256 {aar_sha} (expected {AAR_SHA256})")

    repo_dir = repo / Path(*GROUP.split(".")) / ARTIFACT / VERSION
    repo_dir.mkdir(parents=True, exist_ok=True)
    out_aar = repo_dir / AAR_NAME
    tmp_aar = repo_dir / (AAR_NAME + ".tmp")

    try:
        with zipfile.ZipFile(src_aar) as zin:
            entries = [(info, zin.read(info.filename)) for info in zin.infolist()]
        found = False
        with zipfile.ZipFile(tmp_aar, "w") as zout:
            for info, data in entries:
                if info.filename == JNI_ENTRY:
                    found = True
                    data = patch_jni(data)
                    print(
                        f"  patched {JNI_ENTRY}: NOP at 0x{PATCH_OFFSET:x}, "
                        f"sha256={sha256_bytes(data)}"
                    )
                zout.writestr(info, data)
        if not found:
            fail(f"{JNI_ENTRY} not found in AAR")
        tmp_aar.replace(out_aar)
        shutil.copyfile(src_pom, repo_dir / POM_NAME)
        for artifact in (out_aar, repo_dir / POM_NAME):
            digest = hashlib.sha1(artifact.read_bytes()).hexdigest()
            artifact.with_name(artifact.name + ".sha1").write_text(digest + "\n")
    finally:
        if tmp_aar.exists():
            tmp_aar.unlink()

    print(f"Installed patched LiteRT-LM AAR into {repo_dir}")
    print(f"  {out_aar} sha256={sha256_bytes(out_aar.read_bytes())}")


if __name__ == "__main__":
    main()
