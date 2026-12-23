# Poco F6 (SM8635) Qualcomm Hexagon NPU fork

> **Unofficial experimental fork.** Not affiliated with Google. The upstream project is
> [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).

The default branch of this fork is [`f6-npu`](https://github.com/TigranAko/gallery/tree/f6-npu),
based on upstream tag `1.0.23`. The `main` branch remains an unmodified mirror of upstream.

## What is changed

- `model_allowlists/1_0_23.json`
  - Adds the `Gemma3-1B-IT NPU` model (`Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm`, 690,143,232 bytes).
  - Adds `sm8550`, `sm8550p` and `sm8635` to the `qualcomm_hexagon_v73` device-requirement group.
  - Serves the model from a ModelScope mirror, so no Hugging Face token is needed.
- `Android/src/gradle/libs.versions.toml`: `litertlm-android` **0.21.0**.
- `Android/src/app/build.gradle.kts`: `jniLibs.useLegacyPackaging = true`, arm64-v8a only.
- Native NPU stack (beta.4):
  - **LiteRT-LM** `0.21.0` JNI (`liblitertlm_jni.so`), `libLiteRt.so` from `litert-ynnpack` 2.5.0.
  - **LiteRT NPU runtime Qualcomm** `2.5.0`: `libLiteRtCompilerPlugin_Qualcomm.so` (contains
    SM8635) and `libLiteRtDispatch_Qualcomm.so`.
  - **QNN** `2.53.0`: `libQnnHtp.so`, `libQnnHtpPrepare.so` (needed for JIT compilation),
    `libQnnHtpV73Skel.so`, `libQnnHtpV73Stub.so`, `libQnnSystem.so`.
  - CI pins the Maven AAR SHA-256 hashes and `scripts/verify_f6_apk.py` checks every library's
    exact size/hash and the new `LiteRtDispatchQueryInterface` / `LiteRtCompilerPluginQueryInterface`
    entry points.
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
    `npu-compile-failed`).
  - Close other heavy apps before compiling. A 1B SRQ JIT compile can use several GB of RAM and take
    minutes.
- SRQ / Q8 model pipeline scripts moved into [`scripts/`](scripts/):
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

- **SM8635 is Hexagon V73.** Models compiled for SM8550/SM8650/SM8450 are not interchangeable, and
  older precompiled SM8550 models only work within their original context limits (usually 1280
  tokens).
- For generic LiteRT-LM NPU execution, SRQ models keep the mask input and logits output FLOAT32;
  KV-cache signature I/O is INT16. Calibration uses mask values `0/-100`, not `-FLT_MAX`.
- DUS (KV cache update) stays on CPU; 27 prefill + 26 decode = 53 QNN contexts.
- Python LiteRT-LM 0.21.0 bindings set the dispatch library dir at the wrong struct offset
  (`0x138` instead of `0x150`), so NPU compiler plugin loading falls back to CPU unless patched.
  The Android JNI 0.21.0 sets the field through C++ directly and does not need that patch. With the
  Python patch, LiteRT-LM 0.21.0 + plugin 2.5.0 + QNN 2.53 compiled and ran the Gemma3-270M SRQ
  model on QNN (verified on device in Termux, `270m_021_plugin250p.log`).
- Do not run a heavy QNN JIT compile in Termux at the same time as `~/start_npu.sh` /
  `llama-server`. A full 1B compile can consume ~9 GB RAM/IOVA, causing Android LMK to kill apps
  and `llama-server` to fail `HTP0 buffer mapping failed`. After the compile process stops,
  `~/start_npu.sh` works again. The in-app compiler is safer for the phone because the system can
  reclaim apps, but close background apps before compiling.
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

1. Install the APK and open **Edge Gallery** (`com.google.aiedge.gallery`).
2. Download/import a `.litertlm` model (e.g. Gemma3-1B-IT NPU or the SRQ 1B build).
3. Open **Settings → Compile model for this NPU**, select the model and start compilation.
   Watch progress/logcat; after success check `Downloads` for the compile report.
4. In the model settings choose the **NPU** accelerator, start a chat and test short and long
   prompts. If initialization fails, use **Settings → Save diagnostic logs** and inspect
   `Downloads/gallery-f6-diagnostics-*.txt`.
5. Also verify the existing `~/start_npu.sh` llama-server still starts and responds after NPU use.

## Automated checks (no device required)

- `F6NpuAllowlistTest` parses the real `model_allowlists/1_0_23.json`, selects the `sm8635` NPU
  mapping and asserts that the `qualcomm_hexagon_v73` device-requirement set accepts SM8635.
- `scripts/verify_f6_apk.py` checks the release APK: exact sizes/SHA-256 of the plugin, dispatch,
  QNN 2.53 V73/Prepare libraries and LiteRT-LM 0.21.0 JNI, `libLiteRt.so` presence, exported
  compiler/dispatch interfaces, SM8635 support in the plugin, deflated native libs, and
  arm64-v8a only.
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
- Beta.4 (versionCode 55) updates to LiteRT-LM 0.21.0 + LiteRT NPU runtime 2.5.0 + QNN 2.53.0,
  adds **Compile model for this NPU**, and moves the SRQ/Q8 scripts into the repository.
  GitHub Actions run `51259287592` (commit `bcd54157`) succeeded: `F6NpuAllowlistTest` passed,
  `scripts/verify_f6_apk.py` passed all checks, and the stable signing key was confirmed.
  APK: 176,414,348 bytes, SHA-256
  `fe15918d22155b472f173a75453c547ede2f940b94ca319f15de20c9c4ceea65`
  (artifact zip 111,545,469 bytes, SHA-256
  `8d74ba63b3b2010adcb600e7ef4ece951168cf61aa635407c13bbe850aca5819`).
- On-device NPU verification of the installed beta.4 APK (chat, compile, benchmark): **pending**.
