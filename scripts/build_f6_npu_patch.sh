#!/usr/bin/env bash
# Build the tiny arm64 JNI-less FP16 capability patch library used by the F6 fork.
# Requires a clang with an Android arm64 (bionic) sysroot, e.g. Termux clang.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=Android/src/app/src/main/cpp/f6_npu_patch.c
OUT=Android/src/app/src/main/jniLibs/arm64-v8a/libf6npu_patch.so
mkdir -p "$(dirname "$OUT")"
clang --target=aarch64-linux-android31 -shared -fPIC -O2 \
  -Wl,--build-id=sha1 -Wl,-soname,libf6npu_patch.so \
  -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack -Wl,-z,max-page-size=16384 \
  -o "$OUT" "$SRC" \
  -I/data/data/com.termux/files/usr/include \
  /system/lib64/liblog.so -ldl
chmod 644 "$OUT"
readelf -d "$OUT" | grep NEEDED
sha256sum "$OUT"
