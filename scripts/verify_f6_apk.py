#!/usr/bin/env python3
# Copyright 2026 TigranAko
# SPDX-License-Identifier: Apache-2.0
"""Verify the F6 NPU payload inside a release APK without an Android device.

This validates the things that a misconfigured Gradle workflow usually breaks:
the QNN V73 runtime (including the Prepare library used for on-device JIT
compilation), the LiteRT 2.5.0 Qualcomm compiler plugin (patched by
scripts/patch_f6_qnn_plugin.py to keep DynamicUpdateSlice on the CPU) and
dispatch library, the LiteRT-LM 0.21.0 JNI, the SM8635 FP16-capability patch
helper, compressed native libs (so Android extracts them to nativeLibraryDir)
and an arm64-only APK.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile

# liblitertlm_jni.so is patched by scripts/patch_f6_litertlm_jni.py: the
# conditional branch at 0x5eb414 (HasNvidiaDispatchLibrary) is NOPed so the
# Qualcomm compiler plugin directory is always populated from nativeLibraryDir.
LITERTLM_JNI_PATCH_OFFSET = 0x5EB414
LITERTLM_JNI_NOP = bytes.fromhex("1f2003d5")

# libLiteRtCompilerPlugin_Qualcomm.so is patched by scripts/patch_f6_qnn_plugin.py:
# 0x5d610 b.ne -> b so DynamicUpdateSlice always takes the CPU fallback path.
QNN_PLUGIN_DUS_PATCH_OFFSET = 0x5D610
QNN_PLUGIN_DUS_PATCH = bytes.fromhex("45000014")  # b 0x5d724

# path -> (size, sha256) for the F6 native stack:
#   litert-npu-runtime-qualcomm 2.5.0 (Maven, pinned in the workflow)
#   qnn-runtime 2.53.0 (Maven Central, pinned in the workflow)
#   litertlm-android 0.21.0 (Gradle AAR, patched by the workflow)
#   libf6npu_patch.so (built from Android/src/app/src/main/cpp/f6_npu_patch.c)
EXPECTED_LIBS = {
    "lib/arm64-v8a/libLiteRtCompilerPlugin_Qualcomm.so": (
        969_880,
        "cfed95f0700a948d7c5b059548258d04fd37f969830413960323dd8be5bd47d0",
    ),
    "lib/arm64-v8a/libLiteRtDispatch_Qualcomm.so": (
        494_744,
        "fd9bf0a5f08ead80557e8a51f29381abdec750e3db49f18985354a0b5cde126e",
    ),
    "lib/arm64-v8a/libQnnHtp.so": (
        5_124_472,
        "327c4d8d0fde344f179e01a45d5f1a87ceb8b2781dc832ee40a16b00ad6354a3",
    ),
    "lib/arm64-v8a/libQnnHtpPrepare.so": (
        91_626_448,
        "76c4c6aebd2a8b2d1b124c883204fec671eb3b8294a9efe95f47b60198a54757",
    ),
    "lib/arm64-v8a/libQnnHtpV73Skel.so": (
        20_852_764,
        "ca2a2b232060b49d521db80ec76ab32bb8e3485975ae4e1858f6fc4bc3985e9c",
    ),
    "lib/arm64-v8a/libQnnHtpV73Stub.so": (
        816_224,
        "7398b503abec7f3d8b835cdb06787c8e253b7e6527ed1926d7a5bcd969ac27cb",
    ),
    "lib/arm64-v8a/libQnnSystem.so": (
        4_319_464,
        "edb7a38e50fb1351aa45a21150bf7b21f04ee9ff1276d4e420c23d5462141de3",
    ),
    "lib/arm64-v8a/liblitertlm_jni.so": (
        10_005_600,
        "2ea5629b44237769c11d23e4db0b03418aab0ee2ed42d1f9b91a64e953d9c82a",
    ),
    "lib/arm64-v8a/libf6npu_patch.so": (
        16_080,
        "1848ff2f7c0dbbe5dfa9bcf8cb3a2bd63bfa79a5c18fe0242b38f3946e1ef10e",
    ),
}


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    if len(sys.argv) != 2:
        fail("usage: verify_f6_apk.py <app-release.apk>")
    apk_path = sys.argv[1]
    print(f"Verifying {apk_path}")

    with zipfile.ZipFile(apk_path) as apk:
        broken = apk.testzip()
        if broken is not None:
            fail(f"corrupt zip entry: {broken}")

        names = set(apk.namelist())
        for required in ("AndroidManifest.xml", "resources.arsc", "classes.dex"):
            if required not in names:
                fail(f"missing {required}")

        for path, (expected_size, expected_sha) in EXPECTED_LIBS.items():
            info = apk.getinfo(path) if path in names else None
            if info is None:
                fail(f"missing native library: {path}")
            if info.file_size != expected_size:
                fail(
                    f"unexpected size for {path}: {info.file_size} "
                    f"(expected {expected_size})"
                )
            actual_sha = hashlib.sha256(apk.read(path)).hexdigest()
            if actual_sha != expected_sha:
                fail(
                    f"unexpected SHA-256 for {path}: {actual_sha} "
                    f"(expected {expected_sha})"
                )
            if info.compress_type != zipfile.ZIP_DEFLATED:
                fail(
                    f"{path} is not compressed; Android would not extract it "
                    "to nativeLibraryDir"
                )
            print(f"  ok {path} ({info.file_size} bytes, deflated)")

        abis = sorted(
            {
                name.split("/")[1]
                for name in names
                if name.startswith("lib/") and name.count("/") >= 2
            }
        )
        if abis != ["arm64-v8a"]:
            fail(f"APK is not arm64-only; found ABIs: {abis}")
        print("  ok arm64-v8a only")

        # LiteRT 2.5.0's JNI needs libLiteRt.so from litert-ynnpack.
        if "lib/arm64-v8a/libLiteRt.so" not in names:
            fail("missing libLiteRt.so required by litertlm 0.21.0")
        print("  ok libLiteRt.so present")

        # litertlm 0.21.0 uses LiteRtDispatchQueryInterface, not the old
        # LiteRtDispatchGetApi entry point.
        dispatch = apk.read("lib/arm64-v8a/libLiteRtDispatch_Qualcomm.so")
        if b"LiteRtDispatchQueryInterface" not in dispatch:
            fail("dispatch library does not export LiteRtDispatchQueryInterface")
        print("  ok dispatch exposes LiteRtDispatchQueryInterface")

        plugin = apk.read("lib/arm64-v8a/libLiteRtCompilerPlugin_Qualcomm.so")
        if b"LiteRtCompilerPluginQueryInterface" not in plugin:
            fail("compiler plugin does not export LiteRtCompilerPluginQueryInterface")
        if b"SM8635" not in plugin:
            fail("compiler plugin does not contain SM8635 support")
        patch_insn = plugin[
            QNN_PLUGIN_DUS_PATCH_OFFSET : QNN_PLUGIN_DUS_PATCH_OFFSET
            + len(QNN_PLUGIN_DUS_PATCH)
        ]
        if patch_insn != QNN_PLUGIN_DUS_PATCH:
            fail(
                "compiler plugin is not patched to reject DynamicUpdateSlice at "
                f"0x{QNN_PLUGIN_DUS_PATCH_OFFSET:x}: found {patch_insn.hex()}, "
                f"expected {QNN_PLUGIN_DUS_PATCH.hex()}"
            )
        print(
            "  ok compiler plugin exposes the interface, supports SM8635 and "
            "has the DUS-reject patch"
        )

        jni = apk.read("lib/arm64-v8a/liblitertlm_jni.so")
        if b"Setting compiler plugin library path" not in jni:
            fail("liblitertlm_jni.so is not the LiteRT-LM 0.21.0 build")
        patch_insn = jni[
            LITERTLM_JNI_PATCH_OFFSET : LITERTLM_JNI_PATCH_OFFSET
            + len(LITERTLM_JNI_NOP)
        ]
        if patch_insn != LITERTLM_JNI_NOP:
            fail(
                "liblitertlm_jni.so is not patched for the Qualcomm compiler "
                f"plugin at 0x{LITERTLM_JNI_PATCH_OFFSET:x}: "
                f"found {patch_insn.hex()}, expected NOP {LITERTLM_JNI_NOP.hex()}"
            )
        print("  ok JNI supports compiler plugin loading and carries the F6 NOP patch")

        patch = apk.read("lib/arm64-v8a/libf6npu_patch.so")
        if b"libf6npu_patch.so" not in patch or b"SM8635" not in patch:
            fail("libf6npu_patch.so does not contain the SM8635 capability patch")
        if b"dispatch options shim" not in patch:
            fail("libf6npu_patch.so does not contain the dispatch options shim")
        if b"nativeInstallDispatchOptionsShim" not in patch:
            fail("libf6npu_patch.so does not export the dispatch shim installer")
        print("  ok SM8635 FP16 patch and dispatch options shim present")

    print("F6 NPU APK payload verified.")


if __name__ == "__main__":
    main()
