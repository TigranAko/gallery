# Poco F6 (SM8635) Qualcomm Hexagon NPU fork

> **Unofficial experimental fork.** Not affiliated with Google. The upstream project is
> [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).

GitHub shows the `main` branch by default. In this fork `main` is an unmodified mirror of
upstream, so it does **not** contain the NPU work. The NPU changes live in the
[`f6-npu`](https://github.com/TigranAko/gallery/tree/f6-npu) branch, based on tag `1.0.23`.

## What is changed

Commit [`06a2d37d`](https://github.com/TigranAko/gallery/commit/06a2d37d19a5f88930ca2d7f2589629b0d2df4b9):

- `model_allowlists/1_0_23.json`
  - Adds the `Gemma3-1B-IT NPU` model (`Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm`, 690,143,232 bytes).
  - Adds `sm8550`, `sm8550p` and `sm8635` to the `qualcomm_hexagon_v73` device-requirement group.
  - Serves the model from a ModelScope mirror, so no Hugging Face token is needed.
- `ModelManagerViewModel.kt`
  - Points the model allowlist at this fork's `f6-npu` branch instead of Google's servers.
- `Android/src/app/build.gradle.kts`
  - Enables `jniLibs.useLegacyPackaging` so the QNN `.so` files are extracted to
    `nativeLibraryDir`, where LiteRT-LM loads the Qualcomm dispatch library.
- `.github/workflows/build_android.yaml`
  - Downloads QNN 2.51.1 V73 libraries from the official `ai_edge_gallery_app_sm8550.apk` (1.0.23).
  - Downloads `libLiteRtDispatch_Qualcomm.so` from
    `litert-npu-runtime-qualcomm:2.3.0` (the version that exposes `LiteRtDispatchGetApi` expected
    by `litertlm 0.18.1`).
  - Builds `assembleRelease` and uploads the `gallery-f6-npu` artifact.

## Compatibility choice

This branch intentionally stays on upstream tag `1.0.23`:

- `litertlm-android` 0.18.1
- LiteRT Qualcomm dispatch 2.3.0
- Qualcomm QNN 2.51.1 (Hexagon V73)
- Gemma3-1B-IT q4, 1280-token KV cache, model mirrored on ModelScope

`main` uses a newer `litertlm` (0.20.1). Do not merge `main` into this branch without
re-validating the dispatch/QNN API combination.

## Build

The workflow is manual or push-triggered on `f6-npu`:

```bash
gh workflow run build_android.yaml --ref f6-npu -R TigranAko/gallery
gh run download <run-id> -R TigranAko/gallery -n gallery-f6-npu
```

The release APK is debug-signed and has the application ID `com.google.aiedge.gallery`, so it can
be installed next to the official `com.google.ai.edge.gallery`.

## Test on the device

1. Install the APK and open the new **Edge Gallery** (package `com.google.aiedge.gallery`).
2. Find **Gemma3-1B-IT NPU**, download ~690 MB, and start a chat.
3. Test a short prompt first, then a prompt of 200–300+ tokens to exercise multi-chunk prefill.
4. On failure, capture `logcat` and check for:
   - `libQnnHtpV73Skel.so` being loaded;
   - `qnn_partition` initialization;
   - `Failed to create QNN context: 5005`;
   - `Some ops are not accelerated`;
   - `avc: denied ... vendor_sysfs_soc`.

## Status

- GitHub Actions build: succeeds (run `48376031489`, attempt 2).
- APK: built and available from the workflow artifact.
- On-device NPU verification: **pending**.

This is an experiment, not a promise that SM8635 NPU works in every app build. Risks include the
vendor SELinux policy, the QNN context-binary version embedded in the model, and the dispatch/QNN
version pairing. If QNN context creation fails with `5005`, the first thing to try is QNN 2.50.0.
