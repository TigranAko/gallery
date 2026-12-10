# Poco F6 (SM8635) Qualcomm Hexagon NPU fork

> **Unofficial experimental fork.** Not affiliated with Google. The upstream project is
> [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).

The default branch of this fork is [`f6-npu`](https://github.com/TigranAko/gallery/tree/f6-npu),
which contains the NPU work and is based on upstream tag `1.0.23`. The `main` branch remains an
unmodified mirror of upstream.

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
  - Downloads the complete native stack from the official `ai_edge_gallery_app_sm8550.apk` (1.0.23):
    QNN 2.51.1 V73, `libLiteRtDispatch_Qualcomm.so` and `liblitertlm_jni.so`.
  - Builds `assembleRelease` and uploads the `gallery-f6-npu` artifact.

## Compatibility choice

This branch intentionally stays on upstream tag `1.0.23`:

- `litertlm-android` 0.18.1 (official 1.0.23 `sm8550` build)
- LiteRT Qualcomm dispatch from the official 1.0.23 `sm8550` APK
- Qualcomm QNN 2.51.1 (Hexagon V73) from the same APK
- Gemma3-1B-IT q4, 1280-token KV cache, model mirrored on ModelScope

The mirrored model file was downloaded and checked: 690,143,232 bytes, starts with the `LITERTLM`
magic and has SHA-256
`29426fd343eaeac9d54d67ca2bf72fce8c1f0cce947757e5e9c8009bcf5e72af`.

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

## Automated checks (no device required)

- `F6NpuAllowlistTest` parses the real `model_allowlists/1_0_23.json`, selects the `sm8635` NPU
  mapping and asserts that the `qualcomm_hexagon_v73` device-requirement set accepts SM8635.
- `scripts/verify_f6_apk.py` checks the release APK: QNN V73 libraries and the dispatch library are
  present with the expected sizes, native libraries are deflated (so Android extracts them to
  `nativeLibraryDir`), only `arm64-v8a` is packaged, and `LiteRtDispatchGetApi` is exported.
- GitHub Actions verifies `extractNativeLibs="true"`, the application ID and the APK signature.
- The model file is checked against the allowlist size and a local SHA-256 record.

These checks catch packaging and allowlist regressions, but they cannot execute the Hexagon DSP.
A real NPU smoke test still requires the physical Poco F6.

## Status

- Beta.1 reached the Qualcomm delegate but failed with `Failed to modify graph with delegate` /
  `Failed to create invocation context`. The model hash was correct; the likely cause was mixing
  Maven LiteRT-LM/dispatch with official QNN.
- Beta.2 uses the complete native stack from the official 1.0.23 `sm8550` APK (QNN, dispatch and
  LiteRT-LM). GitHub Actions run `48625360296` succeeds.
- Automated allowlist/APK checks: passed (`F6NpuAllowlistTest` and `scripts/verify_f6_apk.py`,
  including exact SHA-256 checks for all native libraries).
- Beta.2 APK: 136,971,351 bytes, SHA-256
  `0676f38b1dda18195b1c5f37ad8afc25f29be05d15c7ee94f0b69eec3608b218`.
- Beta.2 APK is attached to a draft pre-release.
- On-device NPU verification: **pending**.

This is an experiment, not a promise that SM8635 NPU works in every app build. Risks include the
vendor SELinux policy, the QNN context-binary version embedded in the model, and the dispatch/QNN
version pairing. If QNN context creation fails with `5005`, the first thing to try is QNN 2.50.0.
