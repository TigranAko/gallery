# Poco F6 (SM8635) Qualcomm Hexagon NPU fork

> **Unofficial experimental fork.** Not affiliated with Google. The upstream project is
> [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).

The default branch of this fork is [`f6-npu`](https://github.com/TigranAko/gallery/tree/f6-npu),
based on upstream tag `1.0.23`. The `main` branch remains an unmodified mirror of upstream.

## What is changed

- `model_allowlists/1_0_23.json`
  - Adds the `Gemma3-1B-IT NPU` model with per-SoC files:
    - **SM8550**: precompiled `Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm` (690,143,232 bytes)
      from a ModelScope mirror. This artifact embeds QNN contexts that need 8 MB VTCM and
      **does not run on SM8635** (4 MB VTCM).
    - **SM8635 (Poco F6)**: `Gemma3-1B-IT_q8_srq_sm8635.litertlm` (1,024,721,184 bytes,
      SHA-256 `16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`) from the public
      GitHub Release
      [`f6-npu-models-v1`](https://github.com/TigranAko/gallery/releases/tag/f6-npu-models-v1).
      It contains no embedded QNN contexts; compile it on the phone with **Settings → Compile model
      for this NPU**. No Hugging Face token is needed.
  - Adds `sm8550`, `sm8550p` and `sm8635` to the `qualcomm_hexagon_v73` device-requirement group.
- `Android/src/gradle/libs.versions.toml`: `litertlm-android` **0.21.0**.
- `Android/src/app/build.gradle.kts`: `jniLibs.useLegacyPackaging = true`, arm64-v8a only.
- Native NPU stack (beta.8):
  - **LiteRT-LM** `0.21.0` JNI (`liblitertlm_jni.so`), `libLiteRt.so` from `litert-ynnpack` 2.5.0.
    The JNI is patched by `scripts/patch_f6_litertlm_jni.py`: the conditional branch at
    `0x5eb414` (`HasNvidiaDispatchLibrary`) is replaced with `NOP`, so the existing fallback
    always passes `nativeLibraryDir` as the compiler-plugin directory. Without this patch
    `nativeCreateEngine` calls only `SetLitertDispatchLibDir(...)`, never
    `SetLitertCompilerLibDir(...)`, and LiteRT logs `No compiler library dir set` and silently
    runs the model on the CPU. CI verifies the source AAR SHA-256, the exact instruction before
    patching, the patched JNI SHA-256 and the NOP in the final APK.
  - **LiteRT NPU runtime Qualcomm** `2.5.0`: `libLiteRtCompilerPlugin_Qualcomm.so` (contains
    SM8635) and `libLiteRtDispatch_Qualcomm.so`.
  - **QNN** `2.53.0`: `libQnnHtp.so`, `libQnnHtpPrepare.so` (needed for JIT compilation),
    `libQnnHtpV73Skel.so`, `libQnnHtpV73Stub.so`, `libQnnSystem.so`.
  - **`libf6npu_patch.so`** (built from `Android/src/app/src/main/cpp/f6_npu_patch.c` with
    `scripts/build_f6_npu_patch.sh`): loaded from `F6NpuPatch` before any NPU `Engine` is created
    (compile, chat or benchmark). It flips the QNN 2.53 SM8635 `SocInfo` FP16 capability byte
    (`+0x2d`, `0 → 1`) in `libQnnHtpPrepare.so`. Without this patch QNN's offline op validator
    rejects float/INT16 ops with `The SocModel doesn't support FP16` (`error=3110`), so the
    compiler plugin falls back to CPU. It also patches the Qualcomm dispatch `2.5.0` interface
    table (`invocation_context_set_options`, 25th entry point) so per-run `LiteRtOptions`
    without a Qualcomm payload return `kLiteRtStatusErrorUnsupported` (5) instead of
    `kLiteRtStatusErrorNotFound` (6); LiteRT then keeps the compile-time options instead of
    failing `Node number 79 (DELEGATE)`. `F6NpuPatch.status()` reports `loaded+options_shim` when
    both patches are installed. The patch is a no-op on other SoCs and is version-specific: QNN
    and dispatch/plugin must stay pinned to `2.53.0` / `2.5.0` until offsets and hashes are
    revalidated.
  - CI pins the Maven AAR SHA-256 hashes and `scripts/verify_f6_apk.py` checks every library's
    exact size/hash (including the patched `liblitertlm_jni.so` and `libf6npu_patch.so`) and the
    `LiteRtDispatchQueryInterface` / `LiteRtCompilerPluginQueryInterface` entry points.
- In-app diagnostics (`common/NpuDiagnostics.kt`):
  - Continuously captures this app's own logcat without `adb` or `READ_LOGS`.
  - **Settings → Save diagnostic logs** writes device info, native library hashes and the app
    logcat to public `Downloads/gallery-f6-diagnostics-<timestamp>-<reason>.txt` via MediaStore.
  - Chat initialization errors automatically save a report as well.
- **Settings → Compile model for this NPU**:
  - Lists downloaded and imported `.litertlm` models available on the device.
  - Initializes LiteRT-LM with `Backend.NPU(nativeLibraryDir)` and a persistent app-owned cache at
    `files/npu_compile_cache`. This runs the Qualcomm compiler plugin (JIT) on the phone and writes
    the compiled QNN graph to disk.
  - NPU chat (`LlmChatModelHelper`) uses the **same** persistent cache directory, so the first chat
    start after compilation loads the cache instead of compiling again.
  - Shows elapsed time, live logcat progress and cache size; monitors free RAM/storage before
    starting; writes a full compile report to `Downloads` (reason `npu-compile` or
    `npu-compile-failed`). The report includes the `libf6npu_patch.so` load status and parsed
    NPU log signals: `compiler_plugins_applied`, QNN contexts, serialized context binaries,
    cache hit, and `no_compiler_library_dir_set`.
  - `engine.initialize()` returning is not treated as success on its own: if logcat contains
    `No compiler library dir set` or the compiler plugin applied 0 plugins without QNN contexts
    or a cache hit, the compile is reported as failed because the model would run on the CPU.
  - Close other heavy apps before compiling. A 1B SRQ JIT compile can use several GB of RAM and take
    minutes.
- SRQ / Q8 model pipeline scripts live in [`scripts/`](scripts/):
  - `pack_f6_q8_model.py` — repack the public Q8 `.task` into `.litertlm`.
  - `prune_q8_sigs.py`, `q8_calibrate.py`, `calib_tokens.json` — signature pruning and
    calibration of the Q8 TFLite graph.
  - `q8_srq_quantize.py` — SRQ recipe (INT16 activations / INT8 weights) via
    `litert_quantizer` 0.13.0.
  - `fix_signature_io.py`, `make_kv_io_int16.py`, `optimize_srq_embed.py`,
    `swap_dus_pairs.py`, `fast_tflite.py` — signature I/O fixes (FLOAT32 mask/logits, INT16
    KV cache I/O), embedding ROPE removal to 53 QNN contexts, and adjacent KV DUS pairs.
  - `patch_f6_model.py` — small-VTCM / reduced-prefill FlatBuffer patcher for existing Gemma3
    NPU models.

## Compatibility note

- **SM8635 is Hexagon V73**, but it has only **4 MB VTCM**. Precompiled SM8550 QNN contexts request
  8 MB VTCM, so loading them fails with
  `Request feature vtcm size with value 8388608 unsupported`, `Failed to create context from binary
  with err 0x138d`, `Failed to create QNN context: 5005`. Do not use precompiled SM8550/SM8650/
  SM8450 NPU artifacts on the Poco F6.
- QNN 2.53 marks SM8635 as not supporting FP16 in `libQnnHtpPrepare.so`. The hardware supports
  FP16; `libf6npu_patch.so` patches the runtime `SocInfo` table (`+0x2d = 1`) before compilation.
  Forcing the SoC model or VTCM size is not required. Verified in Termux with
  LiteRT-LM 0.21.0 + plugin 2.5.0 + dispatch 2.5.0 + QNN 2.53.0 on Gemma3-270M SRQ: with the patch
  `prefill_128` (99 MB) and `decode` (275 MB) QNN contexts compile and execute on the NPU; without
  it the offline validator rejects ops with `error=3110`. The old `litert-options-shim` is not
  needed for dispatch 2.5.0.
- For generic LiteRT-LM NPU execution, SRQ models keep the mask input and logits output FLOAT32;
  KV-cache signature I/O is INT16. Calibration uses mask values `0/-100`, not `-FLT_MAX`.
- DUS (KV cache update) stays on CPU; 27 prefill + 26 decode = 53 QNN contexts.
- Python LiteRT-LM 0.21.0 bindings set the dispatch library dir at the wrong struct offset
  (`0x138` instead of `0x150`), so NPU compiler plugin loading falls back to CPU unless patched.
  The Android JNI 0.21.0 has a different bug: `nativeCreateEngine` sets only the dispatch library
  dir and never the compiler library dir. Beta.6 patches `liblitertlm_jni.so` to enable the
  existing fallback that reuses `nativeLibraryDir` as the compiler-plugin directory. Verified in
  Termux with the patched 0.20.1 stand: the compiler plugin loads, applies to the model and
  creates QNN contexts; the same log signals are now checked in-app.
- Do not run a heavy QNN JIT compile in Termux at the same time as `~/start_npu.sh` /
  `llama-server`. A full 1B compile can consume ~9 GB RAM/IOVA, causing Android LMK to kill apps
  and `llama-server` to fail `HTP0 buffer mapping failed`. Stop `llama-server` before compiling in
  the app, and restart it afterwards to verify the llama.cpp NPU path still works.
- A 4B model (e.g. Qwen3.5-4B) still has no ready-made SM8635 NPU artifact and does not fit a
  12 GB phone as a JIT compile; use the existing llama.cpp HTP0 path for Qwen3.5-4B 16K.

## Build

The workflow is manual or push-triggered on `f6-npu`:

```bash
gh workflow run build_android.yaml --ref f6-npu -R TigranAko/gallery
gh run download <run-id> -R TigranAko/gallery -n gallery-f6-npu
```

The APK uses the application ID `com.google.aiedge.gallery`, so it can be installed next to the
official app. Stable release builds are signed with the GitHub Actions `F6_KEYSTORE_BASE64`
secret; local builds without the key are debug-signed. The fork still labels builds **beta**
until NPU chat, NPU compile and the benchmark are verified on the physical Poco F6.

## Test on the device

1. Install the beta.8 APK (versionCode 59) and open **Edge Gallery**.
2. Stop `llama-server` / `~/start_npu.sh` and close other heavy apps.
3. In **Model Manager**, download `Gemma3-1B-IT NPU` (on SM8635 the allowlist now points to
   `Gemma3-1B-IT_q8_srq_sm8635.litertlm`, ~977 MiB from GitHub Releases). The old downloaded
   `Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm` is incompatible and can be deleted.
4. Open **Settings → Compile model for this NPU**, select `Gemma3-1B-IT NPU` and start compilation.
   Watch progress/logcat; after success check `Downloads` for the compile report
   (`gallery-f6-diagnostics-*-npu-compile*.txt`).
5. In the model settings choose the **NPU** accelerator, start a chat and test short and long
   prompts. The chat report should show `f6_patch=loaded+options_shim`, no
   `Failed to find Qualcomm options in LiteRtOptions`, and successful NPU graph execution. If
   inference fails, use **Settings → Save diagnostic logs** and inspect
   `Downloads/gallery-f6-diagnostics-*.txt`.
6. Run the benchmark on NPU and check that `~/start_npu.sh` still starts and responds on
   `/v1/models` after NPU use.

## Automated checks (no device required)

- `F6NpuAllowlistTest` parses the real `model_allowlists/1_0_23.json`, verifies the SM8550 mapping
  still uses the ModelScope precompiled model, verifies SM8635 uses the GitHub Release SRQ model
  with the exact size and not the incompatible SM8550 artifact, and asserts that
  `qualcomm_hexagon_v73` accepts SM8635.
- `scripts/verify_f6_apk.py` checks the release APK: exact sizes/SHA-256 of the plugin, dispatch,
  QNN 2.53 V73/Prepare libraries, LiteRT-LM 0.21.0 JNI and `libf6npu_patch.so`, `libLiteRt.so`
  presence, exported compiler/dispatch interfaces, SM8635 support in the plugin, deflated native
  libs, and arm64-v8a only.
- GitHub Actions verifies `extractNativeLibs="true"`, the application ID, and the signing
  certificate.
- These checks validate packaging/configuration, but they cannot execute the Hexagon DSP. Real
  on-device NPU verification is still required.

## Status

- Beta.1 reached the Qualcomm delegate but failed with `Failed to modify graph with delegate`.
- Beta.2 switched to the official 1.0.23 sm8550 native stack (QNN 2.51.1 + dispatch +
  LiteRT-LM 0.18.1) and passed CI.
- Beta.3 added in-app logcat/report diagnostics and stable GitHub Actions signing
  (versionCode 54, APK 137,020,807 bytes,
  SHA-256 `e75c41e3...`).
- Beta.4 (versionCode 55) updated to LiteRT-LM 0.21.0 + LiteRT NPU runtime 2.5.0 + QNN 2.53.0,
  added **Compile model for this NPU**, and moved the SRQ/Q8 scripts into the repository.
  GitHub Actions run `51259287592` (commit `bcd54157`) succeeded: `F6NpuAllowlistTest` passed,
  `scripts/verify_f6_apk.py` passed all checks, and the stable signing key was confirmed.
  APK: 176,414,348 bytes, SHA-256
  `fe15918d22155b472f173a75453c547ede2f940b94ca319f15de20c9c4ceea65`.
  On-device beta.4 diagnostics showed that both chat and compile failed on the official
  precompiled `Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm` because its embedded QNN context requests
  8 MB VTCM on the 4 MB VTCM SM8635 (`QnnDsp Request feature vtcm size with value 8388608
  unsupported`, `Failed to create QNN context: 5005`). The beta.4 allowlist mapping SM8635 to that
  SM8550 file was the root cause of that failure.
- Beta.5 (versionCode 56):
  - Adds `libf6npu_patch.so` / `F6NpuPatch` to enable the SM8635 FP16 capability in QNN 2.53 before
    NPU compilation, chat or benchmark.
  - Switches the SM8635 allowlist entry to the SRQ 1B model `Gemma3-1B-IT_q8_srq_sm8635.litertlm`
    hosted on GitHub Release `f6-npu-models-v1`; SM8550 keeps the precompiled model.
  - GitHub Actions run `51376925850` (commit `924b0780`) succeeded: `F6NpuAllowlistTest`,
    `scripts/verify_f6_apk.py` (including `libf6npu_patch.so` hash and SM8635 patch marker) and
    stable signing checks passed.
  - APK: 176,419,757 bytes, SHA-256
    `0471cfcbca14b98a8af04d15f00c65a49e6ef64f9af9ca9ef0ab30952e2aca7d`.
  - The 1,024,721,184-byte model is also copied to
    `/storage/emulated/0/Download/Gemma3-1B-IT_q8_srq_sm8635.litertlm` (same SHA-256) so it can be
    imported directly from local storage; the public release asset is assembled from parts by the
    `Assemble F6 NPU model` workflow (`.github/workflows/assemble_f6_model.yaml`).
  - On-device verification of NPU compile, NPU chat and benchmark: **pending**.
- Beta.6 (versionCode 57):
  - Fixes the root cause of silent CPU fallback: LiteRT-LM 0.21.0 JNI never set the compiler
    plugin directory. `scripts/patch_f6_litertlm_jni.py` NOPs the `HasNvidiaDispatchLibrary`
    branch at `0x5eb414` in `liblitertlm_jni.so` so the fallback always passes
    `nativeLibraryDir` as the compiler-plugin directory. CI installs the patched AAR into a local
    Maven repository and verifies the patched JNI SHA-256 and NOP instruction in the APK.
  - `NpuModelCompiler` now parses the app's own logcat during compilation and reports
    `compiler_plugins_applied`, QNN contexts, serialized context binaries, cache hit and
    `no_compiler_library_dir_set`. A run that logs `No compiler library dir set` or applies 0
    plugins without QNN contexts/cache hit is reported as failed instead of a false success.
  - GitHub Actions run `51520213990` (commit `c47402e9`) succeeded: `F6NpuAllowlistTest`,
    `scripts/verify_f6_apk.py` (including patched JNI hash/NOP and `libf6npu_patch.so`) and stable
    signing checks passed.
  - APK: 176,430,493 bytes, SHA-256
    `9469e791b2f9349807b0d9c7f79298dec9f7c122edcf0f97c74f4c2119301469`, copied to
    `/storage/emulated/0/Download/Gallery-F6-NPU-1.0.23-arm64-beta.6.apk`.
  - On-device beta.6 diagnostics confirmed the patched JNI loads the compiler plugin and QNN
    compiles all 27 subgraphs (1 prefill + 26 decode partitions) and serializes context binaries,
    but the app process died near the end of serialization before writing the cache file. The
    report stopped after `QnnContext_getBinary done ... context = 0x1a` with no crash buffer,
    consistent with the process being frozen/LMK-killed while in the background or with a native
    abort whose logcat writer died with it.
- Beta.7 (versionCode 58):
  - GitHub Actions run `51595937209` succeeded: `F6NpuAllowlistTest`,
    `scripts/verify_f6_apk.py` and stable signing checks passed. APK: 176,448,657 bytes,
    SHA-256 `59bc0e6ddb90f34e9444766cac5ba162c1c3c9dbf6c0928e6b78cb0af1970887`, copied to
    `/storage/emulated/0/Download/Gallery-F6-NPU-1.0.23-arm64-beta.7.apk`.
  - Runs NPU compilation under a `dataSync` foreground service (`NpuCompileService`) with a
    partial wake lock, so the process stays unfrozen and has foreground priority while the
    multi-minute native compile and cache write run (the screen may be turned off).
  - Adds a crash-safe compile journal (`cache/diagnostics/npu-compile-timeline.txt`) with
    `event=start`, stage transitions, periodic heartbeats (RSS/HWM/VmSize, MemAvailable, cache
    bytes, signals, last log line), `event=outcome` and `event=finished`. The journal is synced
    to disk on every line.
  - `libf6npu_patch.so` installs async-signal-safe crash handlers for `SIGABRT/SIGSEGV/SIGBUS/
    SIGILL/SIGFPE` that append `native-crash.txt` with signal, fault address and PC/LR/SP before
    exiting.
  - On the next launch, `NpuDiagnostics` archives the previous session's logcat/journal/crash
    marker and automatically saves a `npu-compile-aborted` report to `Downloads` if the journal
    has no `event=finished` line, so a process death is captured without adb or manual action.
  - On-device beta.7 verification (report
    `gallery-f6-diagnostics-20261224-165748-npu-compile.txt`): NPU JIT compile succeeded with
    `compiler_plugins_applied=1`, `qnn_contexts_created=27`, `serialized_context_bins=27`,
    `jit_model_reserialized=true` and no native crash marker. NPU chat then failed on invoke with
    `Failed to find Qualcomm options in LiteRtOptions` (status 6), `Failed to set dispatch
    invocation options: 6` and `Node number 79 (DELEGATE) failed to invoke`; this is fixed by
    beta.8.
- Beta.8 (versionCode 59):
  - Extends `libf6npu_patch.so` with a Qualcomm dispatch options shim installed before LiteRT
    initializes the dispatch runtime. The shim patches the `LiteRtDispatchInterface_V1`
    `invocation_context_set_options` slot and maps status 6 to status 5 so LiteRT keeps the
    compile-time QNN options. `F6NpuPatch` JNI re-checks installation and diagnostics report
    `loaded+options_shim`.
  - GitHub Actions run `51601897921` (commit `6b2bd8ed`) succeeded: `F6NpuAllowlistTest`,
    `scripts/verify_f6_apk.py` (including the new dispatch-shim marker and JNI export) and
    stable signing checks passed.
  - APK: 176,450,041 bytes, SHA-256
    `6527c58a03e3da04edfcbd224393326abd108c095dc286aaf4167293317cb021`, copied to
    `/storage/emulated/0/Download/Gallery-F6-NPU-1.0.23-arm64-beta.8.apk`.
  - Published as pre-release `v1.0.23-f6-npu-beta.8` with the APK asset.
  - On-device verification of NPU chat and benchmark: **pending**.
