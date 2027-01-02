# Poco F6 (SM8635) Qualcomm Hexagon NPU fork

> **Unofficial experimental fork.** Not affiliated with Google. The upstream project is
> [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).

The default branch of this fork is [`f6-npu`](https://github.com/TigranAko/gallery/tree/f6-npu),
based on upstream tag `1.0.23`. The `main` branch remains an unmodified mirror of upstream.

For the user overview see [README.md](README.md). Device/runtime facts are in
[docs/DEVICE_NOTES.md](docs/DEVICE_NOTES.md), the engineering decision log is in
[docs/DECISIONS.md](docs/DECISIONS.md), and verification/troubleshooting are in
[docs/TESTING.md](docs/TESTING.md) and [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

The primary path for closing upstream
[google-ai-edge/gallery issue #857](https://github.com/google-ai-edge/gallery/issues/857)
(NPU support for SM8635 / Poco F6) is the **Gemma3-1B SRQ** model
`Gemma3-1B-IT_q8_srq_sm8635.litertlm`. On-device beta.9/beta.10 compile and short-prompt chat on
the physical Poco F6 are recorded (observed UI latencies, not a controlled benchmark; see
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)). Qwen3.5 SRQ support is experimental and secondary, is
not required for issue #857, and is not verified on device; Qwen3.5 SRQ NPU experiments have an
unresolved CDSP subsystem restart (SSR) / error 1003.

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
      It contains no embedded QNN contexts; compile it on the phone with **Compile NPU model**
      from the navigation drawer. No Hugging Face token is needed.
  - Adds `sm8550`, `sm8550p` and `sm8635` to the `qualcomm_hexagon_v73` device-requirement group.
- `Android/src/gradle/libs.versions.toml`: `litertlm-android` **0.21.0**.
- `Android/src/app/build.gradle.kts`: `jniLibs.useLegacyPackaging = true`, arm64-v8a only.
- Native NPU stack (beta.9):
  - **LiteRT-LM** `0.21.0` JNI (`liblitertlm_jni.so`), `libLiteRt.so` from `litert-ynnpack` 2.5.0.
    The JNI is patched by `scripts/patch_f6_litertlm_jni.py`: the conditional branch at
    `0x5eb414` (`HasNvidiaDispatchLibrary`) is replaced with `NOP`, so the existing fallback
    always passes `nativeLibraryDir` as the compiler-plugin directory. Without this patch
    `nativeCreateEngine` calls only `SetLitertDispatchLibDir(...)`, never
    `SetLitertCompilerLibDir(...)`, and LiteRT logs `No compiler library dir set` and silently
    runs the model on the CPU. CI verifies the source AAR SHA-256, the exact instruction before
    patching, the patched JNI SHA-256 and the NOP in the final APK.
  - **LiteRT NPU runtime Qualcomm** `2.5.0`: `libLiteRtCompilerPlugin_Qualcomm.so` (contains
    SM8635) and `libLiteRtDispatch_Qualcomm.so`. At build time
    `scripts/patch_f6_qnn_plugin.py` patches the compiler plugin at `0x5d610` (`b.ne 0x5d724` ->
    `b 0x5d724`) so `BuildDynamicUpdateSliceOp` always rejects `DynamicUpdateSlice` and TFLite's
    CPU kernel updates the KV cache instead. The plugin's built-in DUS lowering is Gemma2-only
    (time axis dim 1): for Gemma3 K `[1,1,1280,256]` / V `[1,1,256,1280]` it overwrites every KV
    position with the last token during decode (prefill fails QNN validation with `3110`).
    Rejecting DUS works for any `.litertlm` model and yields 53 QNN contexts for Gemma3-1B SRQ.
    CI verifies the source plugin SHA-256, the exact instruction and the patched plugin SHA-256
    in the APK.
  - **QNN** `2.53.0`: `libQnnHtp.so`, `libQnnHtpPrepare.so` (needed for JIT compilation),
    `libQnnHtpV73Skel.so`, `libQnnHtpV73Stub.so`, `libQnnSystem.so`.
  - **`libf6npu_patch.so`** (built from `Android/src/app/src/main/cpp/f6_npu_patch.c` with
    `scripts/build_f6_npu_patch.sh`): loaded from `F6NpuPatch` before any NPU `Engine` is created
    (compile, chat or benchmark). It flips the QNN 2.53 SM8635 `SocInfo` FP16 capability byte
    (`+0x2d`, `0 -> 1`) in `libQnnHtpPrepare.so`. Without this patch QNN's offline op validator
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
  - **Settings -> Save diagnostic logs** writes device info, native library hashes and the app
    logcat to public
    `Downloads/Gallery-F6-NPU/logs/gallery-f6-diagnostics-<timestamp>-<reason>.txt` via
    MediaStore.
  - Chat initialization errors automatically save a report as well.
- **Compile NPU model** (navigation drawer, next to Settings and Models):
  - Lists downloaded and imported `.litertlm` models available on the device.
  - Initializes LiteRT-LM with `Backend.NPU(nativeLibraryDir)` and a persistent app-owned cache at
    `files/npu_compile_cache_v2`. This runs the patched Qualcomm compiler plugin (JIT) on the phone
    and writes the compiled QNN graph to disk. The directory is versioned because beta.8 and older
    caches contain the broken decode graph; on first launch the stale `files/npu_compile_cache`
    directory is deleted in the background so its ~2 GB is reclaimed.
  - NPU chat (`LlmChatModelHelper`) uses the **same** persistent cache directory, so the first chat
    start after compilation loads the cache instead of compiling again.
  - Shows elapsed time, live logcat progress and cache size; monitors free RAM/storage before
    starting; writes a full compile report to `Downloads/Gallery-F6-NPU/logs` (reason
    `npu-compile` or
    `npu-compile-failed`). The report includes the `libf6npu_patch.so` load status and parsed
    NPU log signals: `compiler_plugins_applied`, QNN contexts, serialized context binaries,
    cache hit, `no_compiler_library_dir_set`, failed ops (`could not create op`, `No constructible
    op`) and `QnnGraph_finalize` failures.
  - `engine.initialize()` returning is not treated as success on its own: if logcat contains
    `No compiler library dir set` or the compiler plugin applied 0 plugins without QNN contexts
    or a cache hit, the compile is reported as failed because the model would run on the CPU.
  - Fork decision ([D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models)):
    on SM8635 only, the fork adds NPU as an extra, opt-in accelerator for all LiteRT-LM
    `.litertlm` models (allowlist and imported), appended at the end so the existing order/default
    accelerator and `visionAccelerator` are preserved. NPU is never made the default by this
    override, models that already declare NPU keep their declared order, and other SoCs are
    unchanged and out of scope. Under this decision the **Compile NPU model** dialog labels models
    made eligible by the F6 override as `NPU allowed (F6 override)` rather than
    `NPU not declared`. NPU caches are per-device and not shipped in the APK; users must compile
    locally with **Compile NPU model**. Only compile/cache behavior has been observed so far; it
    is experimental, and on-device inference for Gemma-4-E2B-it is not yet verified.
  - Close other heavy apps before compiling. A 1B SRQ JIT compile can use several GB of RAM and take
    minutes.
- SRQ / Q8 model pipeline scripts live in [`scripts/`](scripts/):
  - `pack_f6_q8_model.py` - repack the public Q8 `.task` into `.litertlm`.
  - `prune_q8_sigs.py`, `q8_calibrate.py`, `calib_tokens.json` - signature pruning and
    calibration of the Q8 TFLite graph.
  - `q8_srq_quantize.py` - SRQ recipe (INT16 activations / INT8 weights) via
    `litert_quantizer` 0.13.0.
  - `fix_signature_io.py`, `make_kv_io_int16.py`, `optimize_srq_embed.py`,
    `swap_dus_pairs.py`, `fast_tflite.py` - signature I/O fixes (FLOAT32 mask/logits, INT16
    KV cache I/O), embedding ROPE removal to 53 QNN contexts, and adjacent KV DUS pairs.
  - `patch_f6_model.py` - small-VTCM / reduced-prefill FlatBuffer patcher for existing Gemma3
    NPU models.

## Compatibility note

Device/runtime details and pinned hashes are in
[docs/DEVICE_NOTES.md](docs/DEVICE_NOTES.md#target-hardware-and-os); the rationale for each patch
is in [docs/DECISIONS.md](docs/DECISIONS.md).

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
- DUS (KV cache update) is rejected by the patched plugin and stays on the TFLite CPU kernel, so
  the KV cache is updated only at the requested position for any model layout. Verified on
  `gemma3-1b-q8-srq-full-opt.litertlm`: 53 QNN contexts compile, plain prompt returns
  `The capital of France is **Paris**.`, one-word prompt returns `Paris`, and numbers 1-20 are
  listed correctly. A direct C API decode run on that cache leaves only 253/256 non-zero KV
  elements in position 0 (the broken beta.8 cache filled all 1280 positions), with matching logits
  argmax (138) and CPU/NPU correlation 0.926.
- Python LiteRT-LM 0.21.0 bindings set the dispatch library dir at the wrong struct offset
  (`0x138` instead of `0x150`), so NPU compiler plugin loading falls back to CPU unless patched.
  The Android JNI 0.21.0 has a different bug: `nativeCreateEngine` sets only the dispatch library
  dir and never the compiler library dir. Beta.6 patches `liblitertlm_jni.so` to enable the
  existing fallback that reuses `nativeLibraryDir` as the compiler-plugin directory. Verified in
  Termux with the patched 0.20.1 stand: the compiler plugin loads, applies to the model and
  creates QNN contexts; the same log signals are now checked in-app.
- Keep other heavy apps closed while compiling. A full 1B compile can consume ~9 GB RAM/IOVA,
  causing the Android low-memory killer to terminate background apps.
- **Gemma-4-E2B-it model availability nuance.** The fork beta.10 allowlist
  (`model_allowlists/1_0_23.json`) includes Gemma-4-E2B-it (`gemma-4-E2B-it.litertlm`,
  2,588,147,712 bytes) with `accelerators: gpu,cpu` and `visionAccelerator: gpu`; the app fetches
  the allowlist from the fork's `f6-npu` branch, and the Hugging Face file is public. The model
  declares `accelerators=GPU/CPU` and `supports_npu=false`, and AI Chat settings offer only GPU and
  CPU, yet **Compile NPU model** allows compiling it. On the Poco F6 (SM8635,
  `f6_patch=loaded+options_shim`, LiteRT-LM 0.21.0, LiteRT NPU 2.5.0, QNN 2.53.0), observed
  beta.10 compile/cache reports show the first JIT compile in 100,995 ms (~101 s,
  `elapsed_engine_ms=100,163`) with 1 compiler plugin, 4 QNN contexts and 4 context binaries,
  creating 4 new cache files (1,325 MB) in a 5-file, 3,398,738,448-byte (~3,242 MB) cache; a rerun
  hit the cache in 59,747 ms (~60 s, `elapsed_engine_ms=58,901`) with `new_cache_files=0` and
  `cache_files_total=5`. These are observed compile/cache timings, not token throughput or
  generation benchmarks; on-device inference for Gemma-4-E2B-it is not yet verified. The NPU cache
  is per-device and not shipped in the APK. See [D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models)
  for the SM8635-only opt-in override decision and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- Qwen3.5 SRQ on NPU is experimental and secondary, not required for issue #857, and not verified
  on device; its NPU experiments have an unresolved CDSP subsystem restart (SSR) / error 1003. A
  4B model (e.g. Qwen3.5-4B) still has no ready-made SM8635 NPU artifact and may not fit a 12 GB
  phone as an on-device JIT compile.

## Build

Build and workflow trigger instructions are in [README.md -> Build](README.md#build). The
workflow uses the `com.google.aiedge.gallery` package ID and stable signing when
`F6_KEYSTORE_BASE64` is configured; otherwise CI falls back to debug signing. The fork still
labels builds **beta** until a controlled benchmark and broader device/prompt validation are
available.

## Test on the device

Follow [README.md -> Test it](README.md#test-it) and the
[on-device verification checklist](docs/TESTING.md#on-device-verification-checklist). For
symptom-specific fixes see [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Automated checks (no device required)

See [docs/TESTING.md -> Automated checks](docs/TESTING.md#automated-checks-no-device) for what
`build_android.yaml`, `F6NpuAllowlistTest`, `F6NpuAcceleratorOverrideTest`, and
`scripts/verify_f6_apk.py` check. These checks validate packaging/configuration and the SM8635
runtime override helper logic, but they cannot execute the Hexagon DSP. Real on-device NPU
verification is still required.

## Status

- Beta.1 reached the Qualcomm delegate but failed with `Failed to modify graph with delegate`.
- Beta.2 switched to the official 1.0.23 sm8550 native stack (QNN 2.51.1 + dispatch +
  LiteRT-LM 0.18.1) and passed CI.
- Beta.3 added in-app logcat/report diagnostics and stable GitHub Actions signing
  (versionCode 54, APK 137,020,807 bytes,
  SHA-256 `e75c41e3...`).
- Beta.4 (versionCode 55) updated to LiteRT-LM 0.21.0 + LiteRT NPU runtime 2.5.0 + QNN 2.53.0,
  added in-app NPU model compilation, and moved the SRQ/Q8 scripts into the repository.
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
  - On-device beta.5 verification of NPU compile, NPU chat and benchmark was pending at the time;
    the later beta.9/beta.10 Gemma3-1B evidence is recorded below.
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
    `/storage/emulated/0/Download/Gallery-F6-NPU/releases/Gallery-F6-NPU-1.0.23-arm64-beta.6.apk`.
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
    `/storage/emulated/0/Download/Gallery-F6-NPU/releases/Gallery-F6-NPU-1.0.23-arm64-beta.7.apk`.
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
    marker and automatically saves a `npu-compile-aborted` report to
    `Downloads/Gallery-F6-NPU/logs` if the journal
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
    `/storage/emulated/0/Download/Gallery-F6-NPU/releases/Gallery-F6-NPU-1.0.23-arm64-beta.8.apk`.
  - Published as pre-release `v1.0.23-f6-npu-beta.8` with the APK asset.
  - On-device beta.8 verification
    (`gallery-f6-diagnostics-20261225-*-npu-compile.txt`): options shim active
    (`f6_patch=loaded+options_shim`), NPU chat ran without the Qualcomm options error, and compile
    produced 27 QNN contexts (one decode partition with the DUS bug + 26 prefill partitions).
    However NPU chat output was incoherent (e.g. `The capital of course to answer is the capital
    of France has a...`). Comparing NPU vs CPU decode KV caches proved all 26 K/V caches were
    filled across all 1280 positions on NPU instead of only position 0; CPU-scoring showed
    `Paris` -12.1364 vs `London` -17.6995 on CPU and -13.2949 vs -16.1876 on NPU.
- Beta.9 (versionCode 60):
  - Builds `libLiteRtCompilerPlugin_Qualcomm.so` with `scripts/patch_f6_qnn_plugin.py`: the
    plugin's Gemma2-only `DynamicUpdateSlice` lowering is rejected at `0x5d610`, keeping KV-cache
    updates on the TFLite CPU kernel for any `.litertlm` model. Termux validation with the patched
    plugin compiled `gemma3-1b-q8-srq-full-opt.litertlm` into 53 QNN contexts (2,010,186,176-byte
    cache), answered France/one-word/numbers prompts correctly, and direct decode showed only
    253/256 non-zero KV elements in position 0 with argmax 138 matching CPU.
  - Moves the persistent NPU cache to `files/npu_compile_cache_v2` and automatically deletes the
    stale beta.8 `files/npu_compile_cache` (~2 GB) on first launch so the broken 27-context decode
    graph cannot be reused.
  - Compile diagnostics additionally parse failed ops (`could not create op`, `No constructible
    op`) and non-zero `QnnGraph_finalize done. status`, reporting a plugin failure instead of a
    false CPU fallback success.
  - GitHub Actions run `51899827519` (commit `6f38ca61`) succeeded: `F6NpuAllowlistTest`,
    `scripts/verify_f6_apk.py` (including the DUS-reject instruction at `0x5d610` and the patched
    plugin SHA-256) and stable signing checks passed.
  - APK: 176,454,529 bytes, SHA-256
    `e926e1fdd4c8b2063cd03e7f56841f2539c1c240eab8d29277b038adf387457b`, copied to
    `/storage/emulated/0/Download/Gallery-F6-NPU/releases/Gallery-F6-NPU-1.0.23-arm64-beta.9.apk`.
  - Published as pre-release `v1.0.23-f6-npu-beta.9` with the APK asset.
  - On-device beta.9 verification: report
    `gallery-f6-diagnostics-20261226-083923-npu-compile.txt` shows Gemma3-1B SRQ JIT compile
    success in 120,607 ms (`elapsed_engine_ms=119,459`) with `f6_patch=loaded+options_shim`,
    `compiler_plugins_applied=1`, 53 QNN contexts, 52 serialized context binaries, and a
    2,010,186,176-byte cache (1 file, 1,918 MB). Chat screenshot `screenshot_2.jpg`
    (2026-12-26 08:42:29, local `npu-diag/app-screenshots/` outside git) shows correct Russian
    capital answers on NPU at observed UI timings 3.3 s and 2.6 s, with the CPU answer in the same
    screenshot at 1.4 min. These are observed single-device UI timings, not a controlled
    benchmark.
- Beta.10 (versionCode 60, commit `3c334521`):
  - Moves NPU compilation out of **Settings** into a dedicated **Compile NPU model** dialog in
    the navigation drawer (next to Settings and Models); the Settings entry is removed. The dialog
    lists downloaded/imported `.litertlm` models, shows elapsed time, live progress and cache size,
    and writes the compile report to `Downloads/Gallery-F6-NPU/logs`.
  - GitHub Actions run `51909230508` succeeded: `F6NpuAllowlistTest`, `scripts/verify_f6_apk.py`
    and stable signing checks passed.
  - APK: 176,465,897 bytes, SHA-256
    `933ebef00147fd9cc254133fbf452ce71a8657c7aa9011b724e86a27dee5e8888`, copied to
    `/storage/emulated/0/Download/Gallery-F6-NPU/releases/Gallery-F6-NPU-1.0.23-arm64-beta.10.apk`. The CI artifact
    `gallery-f6-npu` (id `17897397001`) from run `51909230508` was downloaded and its APK SHA-256
    matches this value.
  - Published as pre-release `v1.0.23-f6-npu-beta.10` (target commit `3c334521`, APK asset
    `app-release.apk`, SHA-256
    `933ebef00147fd9cc254133fbf452ce71a865c7aa9011b724e86a27dee5e8888`).
  - On-device beta.10 verification: report
    `gallery-f6-diagnostics-20261227-182811-npu-compile.txt` shows a Gemma3-1B SRQ cache hit in
    6,422 ms (`elapsed_engine_ms=4,795`, `cached_model_hit=true`) with 53 QNN contexts and
    `f6_patch=loaded+options_shim`. Chat screenshot `screenshot_1.jpg` (2026-12-27 18:30:51, local
    outside git) shows a correct fluent Russian greeting answer on NPU at an observed 4.7 s UI
    time vs 1.5 min on CPU. These are observed UI timings, not a controlled benchmark; only one
    device/firmware and short prompts are covered. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
  - On-device beta.10 compile attempts with other `.litertlm` models (Maven plugin, beta.10):
    - `Qwen3_1.7B.litertlm`: compile failed after ~20 s on `q::QNN_RmsNorm`,
      `QnnGraph_finalize status 0x3ea`, `0 compiler plugins were applied successfully`, so LiteRT
      fell back to CPU/GPU (report `20261227-183144-npu-compile-failed`).
    - `Qwen3.5-4B_int8.litertlm`: `qnn_partition_0` finalized `0x0`, `qnn_partition_1` failed on
      `q::flat_from_vtcm` (`0x3ea`) and fell back to CPU (report `20261227-183641-npu-compile-aborted`).
  - On-device beta.10 Gemma-4-E2B-it NPU compile/cache observations (2027-01-02, report
    `app=1.0.23 (60) fork=f6-npu`, Poco F6, SM8635, `f6_patch=loaded+options_shim`, `max_tokens=4000`,
    model target name `Gemma-4-E2B-it`, target size 2,588,147,712 bytes):
    - JIT compile report
      `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162135-npu-compile.txt`:
      `success=true`, `elapsed_ms=100995` (~101 s), `elapsed_engine_ms=100163`, 1 compiler plugin,
      4 QNN contexts, 4 context binaries, cache 5 files / 3,242 MB total (4 new files, 1,325 MB),
      `cache_bytes=3398738448`, `cache_files_total=5`, `new_cache_files=4`.
    - Cache hit report
      `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162455-npu-compile.txt`:
      `success=true`, `elapsed_ms=59747` (~60 s), `elapsed_engine_ms=58901`, `new_cache_files=0`,
      `cache_files_total=5`; LiteRT loaded the compiled model without recompiling.
    - The aborted report
      `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162255-npu-compile-aborted.txt`
      is not a successful measurement.
    - The model declares `accelerators=GPU/CPU supports_npu=false`, and AI Chat settings offer
      only GPU/CPU, while **Compile NPU model** allows compiling it. These are observed
      compile/cache timings only, not token throughput or generation benchmarks; on-device
      inference for Gemma-4-E2B-it is not yet verified. The SM8635-only opt-in override decision is
      recorded in
      [D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models).
- Post-beta.10 `f6-npu` changes (unreleased pre-release candidate, versionName `1.0.23` /
  versionCode `60`):
  - `833ce446`: SM8635-only opt-in runtime NPU override for all LiteRT-LM `.litertlm` models
    ([D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models)); on-device
    Gemma-4-E2B-it compile report now shows `accelerators=GPU/CPU/NPU` and
    `supports_npu=true`.
  - `d74d8903`: fix the `Key Visual token budget is missing in the map` crash when applying
    Gemma-4-E2B-it settings; dynamically added config keys are populated
    ([D13](docs/DECISIONS.md#d13-config-dialog-missing-key-crash-for-dynamically-added-configs)).
    On-device re-test is pending.
  - `d0ec0687`: app diagnostic reports are saved under
    `Downloads/Gallery-F6-NPU/logs/`, and local release/CI APKs are kept under
    `Downloads/Gallery-F6-NPU/releases/`
    ([D12](docs/DECISIONS.md#d12-diagnostics-and-release-downloads-layout)). Existing local logs
    and APKs were moved into these subdirectories. On-device save to the new report path is
    pending.
  - GitHub Actions run `53308099188` (commit `d0ec0687`) succeeded: build, all three F6 unit-test
    classes (`F6NpuAllowlistTest`, `F6NpuAcceleratorOverrideTest`,
    `F6NpuConfigDialogValuesTest`), APK payload verification, and stable signing checks.
    The CI APK is 176,471,233 bytes with SHA-256
    `e0e81badca3333451b51d70cd95e985ab043c035179f6329216360ce3cf97d68`, saved as
    `/storage/emulated/0/Download/Gallery-F6-NPU/releases/gallery-f6-npu-d0ec0687.apk`.
    On-device installation and re-test are pending.
- Termux experiments (beta.10 series commits `19442f96`..`fafee625` and later source-built
    plugin commits on the branch) build a source-built QNN compiler plugin from LiteRT `v2.5.0`
    with DUS/Select/CumSum/RMSNorm/Concat lowerings and a matching source-built `libLiteRt.so`;
    these are not yet integrated into the APK workflow. On Qwen3-1.7B the prefill partition still
    hits QNN VTCM limits (`q::Concat`/Softmax tiling requires 8 MB > 4 MB); see
    [HANDOFF.md](HANDOFF.md) and [docs/DECISIONS.md](docs/DECISIONS.md#d9-qwen-model-compile-failures)
    for the current investigation state.
- **Primary path:** the path intended to address upstream
  [issue #857](https://github.com/google-ai-edge/gallery/issues/857) is Gemma3-1B SRQ on
  beta.9/beta.10. On-device compile and short-prompt chat on the physical Poco F6 are recorded
  (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); a controlled benchmark, longer prompts, and
  other devices/firmware are still pending. Qwen3.5 SRQ work is experimental and secondary, is not
  required for issue #857, and is unverified on device; its NPU experiments have an unresolved
  CDSP subsystem restart (SSR) / error 1003. See
  [D10](docs/DECISIONS.md#d10-gemma3-1b-srq-is-the-primary-path-for-issue-857).
