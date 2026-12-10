# AI Edge Gallery — Poco F6 NPU fork

> **Unofficial experimental fork.** Not affiliated with or endorsed by Google or Qualcomm.
> The upstream project is [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).
>
> **Status: unverified beta.** The APK has passed automated packaging and allowlist checks, but
> the Hexagon NPU path has **not yet been tested on a physical Poco F6**. Treat it as an
> experiment, not a stable release.

[![Build Android APK](https://github.com/TigranAko/gallery/actions/workflows/build_android.yaml/badge.svg?branch=f6-npu)](https://github.com/TigranAko/gallery/actions/workflows/build_android.yaml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## What this fork adds

The upstream Gallery does not expose the Qualcomm Hexagon NPU on SM8635 (Snapdragon 8s Gen 3,
Poco F6). This branch adds it experimentally:

| Component | Version / source |
| --- | --- |
| Upstream base | Gallery tag `1.0.23` |
| LiteRT-LM | `0.18.1`, official 1.0.23 `sm8550` build |
| LiteRT Qualcomm dispatch | official 1.0.23 `sm8550` build (`LiteRtDispatchGetApi`) |
| Qualcomm QNN | `2.51.1`, Hexagon V73 libraries from the same official APK |
| Model | `Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm`, 690,143,232 bytes |
| Model mirror | [ModelScope](https://modelscope.cn/models/litert-community/Gemma3-1B-IT) |
| Allowlist | `sm8635` added to the `qualcomm_hexagon_v73` device-requirement group |

The model file was verified locally: size 690,143,232 bytes, `LITERTLM` magic, SHA-256
`29426fd343eaeac9d54d67ca2bf72fce8c1f0cce947757e5e9c8009bcf5e72af`.

## Install the beta

1. Download `Gallery-F6-NPU-1.0.23-arm64-beta.apk` from [Releases](../../releases).
   If no release is published yet, use the `gallery-f6-npu` artifact of the latest successful
   [Build Android APK](../../actions/workflows/build_android.yaml) run.
2. Allow installation from your browser or file manager.
3. Open the new **AI Edge Gallery** (package `com.google.aiedge.gallery`). It installs next to the
   official app (`com.google.ai.edge.gallery`).

The APK is signed with the Android debug key. Only `arm64-v8a` is packaged.

## Test it

1. Open **Gemma3-1B-IT NPU** and download the ~690 MB model.
2. Ask a short question.
3. Ask a longer prompt (200–300+ tokens) to exercise multi-chunk prefill.
4. If it fails, capture `logcat` and check for:
   - `libQnnHtpV73Skel.so` being loaded;
   - `qnn_partition` initialization;
   - `Failed to create QNN context: 5005`;
   - `Some ops are not accelerated`;
   - `avc: denied ... vendor_sysfs_soc`.

### Known risks

- On-device NPU verification is still pending.
- Each CI run uses a fresh Android debug signing key, so installing a newer beta may require
  uninstalling the previous one.
- Qualcomm SELinux policy may deny access to `vendor_sysfs_soc:sku` on some firmware.
- Newer Gallery versions (`1.0.24+`) use a newer `litertlm`; this branch intentionally stays on
  the `1.0.23` combination that matches the QNN 2.51.1 / dispatch 2.3.0 pair.
- If QNN context creation fails with `5005`, try QNN 2.50.0. If dispatch versioning fails, try the
  dispatch library from the official `sm8550` APK.
- The model and QNN runtime remain subject to their own licenses/terms.

## Automated checks

CI runs without a device and verifies:

- `F6NpuAllowlistTest` parses the real `model_allowlists/1_0_23.json`, selects the `sm8635` NPU
  mapping and checks that `qualcomm_hexagon_v73` accepts SM8635/SM8550 and rejects unrelated SoCs.
- `scripts/verify_f6_apk.py` checks the release APK for the QNN V73 libraries, the dispatch
  library, `LiteRtDispatchGetApi`, compressed native libraries and `arm64-v8a`-only packaging.
- The workflow also checks `extractNativeLibs="true"`, the application ID and the APK signature.

These checks catch allowlist and packaging regressions; they cannot execute the Hexagon DSP.

## Build

```bash
gh workflow run build_android.yaml --ref f6-npu -R TigranAko/gallery
gh run download <run-id> -R TigranAko/gallery -n gallery-f6-npu
```

See [F6_NPU.md](F6_NPU.md) for implementation details and
[the beta release notes](docs/release-notes/v1.0.23-f6-npu-beta.2.md).

## Upstream and license

The `main` branch is an unmodified mirror of upstream. This fork's code is distributed under the
Apache License 2.0, like the upstream project. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The APK also contains third-party components: LiteRT/LiteRT-LM (Apache 2.0), Qualcomm QNN runtime
libraries (Qualcomm terms), and optionally downloaded Gemma model weights (Gemma Terms of Use).
