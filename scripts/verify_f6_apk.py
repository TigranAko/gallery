#!/usr/bin/env python3
# Copyright 2026 TigranAko
# SPDX-License-Identifier: Apache-2.0
"""Verify the F6 NPU payload inside a release APK without an Android device.

This validates the things that a misconfigured Gradle workflow usually breaks:
the QNN V73 libraries, the LiteRT Qualcomm dispatch library, compressed native
libs (so Android extracts them to nativeLibraryDir) and an arm64-only APK.

The sizes and hashes are the ones from the official Google AI Edge Gallery
1.0.23 sm8550 APK. Using that exact native stack keeps LiteRT-LM, dispatch and
QNN on the versions Google shipped together with the Gemma3-1B-IT NPU model.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile

# path -> (size, sha256) from ai_edge_gallery_app_sm8550.apk (1.0.23).
EXPECTED_LIBS = {
    "lib/arm64-v8a/libQnnHtp.so": (
        4_158_352,
        "62e0fe3866e4c7d32d4313ff43bb590d413518975166e23f4b6652b5cc6d69c2",
    ),
    "lib/arm64-v8a/libQnnHtpV73Skel.so": (
        13_018_320,
        "c1e3e23ef676f092d69aa4a32301af78014ca19828a7020d56019d2eae832426",
    ),
    "lib/arm64-v8a/libQnnHtpV73Stub.so": (
        802_632,
        "ad2864e39b7b22d6e3f663c8128d61dab755e72240291d9d5acb2f7b9cceaead",
    ),
    "lib/arm64-v8a/libQnnSystem.so": (
        4_125_232,
        "199371bf2d3e61188bdfd19fbc6c34273d53ba11794444d85ef60e482807ce54",
    ),
    "lib/arm64-v8a/libLiteRtDispatch_Qualcomm.so": (
        461_768,
        "146d02038a225b388dea04b4347070c4d2eaf5863051cab36e9a89969b101eaa",
    ),
    "lib/arm64-v8a/liblitertlm_jni.so": (
        21_846_144,
        "789dde0dc7cb750df34c4e2586b68aabb34db4701d4cd7e911a893ac5fab567c",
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

        # LiteRtDispatchGetApi is the ABI that litertlm 0.18.1 calls.
        dispatch = apk.read("lib/arm64-v8a/libLiteRtDispatch_Qualcomm.so")
        if b"LiteRtDispatchGetApi" not in dispatch:
            fail("dispatch library does not export LiteRtDispatchGetApi")
        print("  ok dispatch exposes LiteRtDispatchGetApi")

    print("F6 NPU APK payload verified.")


if __name__ == "__main__":
    main()
