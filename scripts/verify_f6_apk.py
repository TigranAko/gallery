#!/usr/bin/env python3
# Copyright 2026 TigranAko
# SPDX-License-Identifier: Apache-2.0
"""Verify the F6 NPU payload inside a release APK without an Android device.

This validates the things that a misconfigured Gradle workflow usually breaks:
the QNN V73 libraries, the LiteRT Qualcomm dispatch library, compressed native
libs (so Android extracts them to nativeLibraryDir) and an arm64-only APK.
"""

from __future__ import annotations

import sys
import zipfile

EXPECTED_LIBS = {
    # Qualcomm QNN 2.51.1, taken from ai_edge_gallery_app_sm8550.apk (1.0.23).
    "lib/arm64-v8a/libQnnHtp.so": 4_158_352,
    "lib/arm64-v8a/libQnnHtpV73Skel.so": 13_018_320,
    "lib/arm64-v8a/libQnnHtpV73Stub.so": 802_632,
    "lib/arm64-v8a/libQnnSystem.so": 4_125_232,
    # LiteRT dispatch 2.3.0 (LiteRtDispatchGetApi).
    "lib/arm64-v8a/libLiteRtDispatch_Qualcomm.so": 445_712,
    # LiteRT-LM 0.18.1.
    "lib/arm64-v8a/liblitertlm_jni.so": 22_155_680,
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

        for path, expected_size in EXPECTED_LIBS.items():
            info = apk.getinfo(path) if path in names else None
            if info is None:
                fail(f"missing native library: {path}")
            if info.file_size != expected_size:
                fail(
                    f"unexpected size for {path}: {info.file_size} "
                    f"(expected {expected_size})"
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
