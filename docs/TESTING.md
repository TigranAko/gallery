# Testing and verification

This page separates what can be checked automatically without a phone from what must be verified
manually on the physical Poco F6. Nothing in the automated checks executes the Hexagon DSP.

The primary path for upstream
[google-ai-edge/gallery issue #857](https://github.com/google-ai-edge/gallery/issues/857)
(NPU support for SM8635 / Poco F6) is the **Gemma3-1B SRQ** model
(`Gemma3-1B-IT_q8_srq_sm8635.litertlm`). On-device beta.9/beta.10 verification of that path is
still pending. Qwen3.5 SRQ on NPU is experimental and secondary, is not required for issue #857,
and remains unverified on device; its NPU experiments have an unresolved CDSP subsystem restart
(SSR) / error 1003.

Related documents: [README](../README.md) | [DEVICE_NOTES](DEVICE_NOTES.md) |
[DECISIONS](DECISIONS.md) | [TROUBLESHOOTING](TROUBLESHOOTING.md) | [F6_NPU.md](../F6_NPU.md)

## Automated checks (no device)

### Build Android APK workflow

`.github/workflows/build_android.yaml` runs on `workflow_dispatch` and on pushes to `f6-npu`
that touch relevant Android/allowlist/script/workflow paths. The workflow header and job
declaration are:

```yaml
name: Build Android APK

on:
  workflow_dispatch:
  push:
    branches: ["f6-npu"]
    paths:
      - "Android/**"
      - "model_allowlists/**"
      - "scripts/patch_f6_litertlm_jni.py"
      - "scripts/patch_f6_qnn_plugin.py"
      - "scripts/verify_f6_apk.py"
      - ".github/workflows/build_android.yaml"

jobs:
  build_apk:
    name: Build Android APK
```

Steps:

1. **Download and verify pinned inputs.** Downloads:
   - `litert-npu-runtime-qualcomm-2.5.0.aar` and checks SHA-256
     `f7901259ad8889111fbeb62dc3ed5157345139eef66221f89afb2607ef7acdc2`.
   - `qnn-runtime-2.53.0.aar` (with mirror fallback) and checks SHA-256
     `19145be81c2a0d9d067a8b9570dbda29686946757f482337cff25fd8126bccb7`.
   - `litertlm-android-0.21.0.aar` and `.pom`; the patch script checks the source AAR SHA-256
     `d1a875b6087d9eacbc9bc08a8e516f3a4165184ab65b0a31cb4dfc22f086650b`.
2. **Patch the Qualcomm compiler plugin.** Runs `scripts/patch_f6_qnn_plugin.py`: verifies the
   Maven plugin SHA-256, the original instruction at `0x5d610`, replaces `b.ne 0x5d724` with
   `b 0x5d724` (DUS reject), and verifies the patched plugin SHA-256
   `cfed95f0700a948d7c5b059548258d04fd37f969830413960323dd8be5bd47d0`.
3. **Patch the LiteRT-LM JNI.** Runs `scripts/patch_f6_litertlm_jni.py`: verifies the original
   `liblitertlm_jni.so` size/SHA-256 and instruction at `0x5eb414`, replaces it with `NOP`,
   verifies the patched JNI SHA-256
   `2ea5629b44237769c11d23e4db0b03418aab0ee2ed42d1f9b91a64e953d9c82a`, and installs the patched
   AAR into a local Maven repository used by Gradle.
4. **Build release APK.** Runs `./gradlew assembleRelease`; packaging is `arm64-v8a` only, with
   `jniLibs.useLegacyPackaging = true` so native libraries are compressed and extracted to
   `nativeLibraryDir`.
5. **Allowlist unit test.** Runs
   `./gradlew :app:testReleaseUnitTest --tests '*F6NpuAllowlistTest*'`. The test parses the real
   `model_allowlists/1_0_23.json` and asserts:
   - `Gemma3-1B-IT NPU` exists with `accelerators = "npu"` and
     `deviceRequirement = "qualcomm_hexagon_v73"`.
   - `sm8550` still maps to the ModelScope Q4 model (size 690,143,232).
   - `sm8635` maps to the GitHub Release SRQ model (size 1,024,721,184), not the SM8550 URL.
   - `qualcomm_hexagon_v73` accepts `sm8635` and `sm8550` and rejects an unrelated Tensor device.
6. **Verify APK payload.** Runs `scripts/verify_f6_apk.py app-release.apk`, which checks:
   - ZIP integrity and required entries (`AndroidManifest.xml`, `resources.arsc`, `classes.dex`).
   - Exact size and SHA-256 for the nine pinned native libraries in
     [DEVICE_NOTES](DEVICE_NOTES.md#runtime-stack), and that each native library is deflated.
   - Only `arm64-v8a` ABI is present.
   - `libLiteRt.so` is present.
   - `libLiteRtDispatch_Qualcomm.so` exports `LiteRtDispatchQueryInterface`.
   - `libLiteRtCompilerPlugin_Qualcomm.so` exports
     `LiteRtCompilerPluginQueryInterface`, contains `SM8635`, and has the patched DUS instruction
     at `0x5d610` (`45000014`).
   - `liblitertlm_jni.so` contains `Setting compiler plugin library path` and the NOP at
     `0x5eb414`.
   - `libf6npu_patch.so` contains the `SM8635`/`libf6npu_patch.so` markers, the dispatch options
     shim marker, and exports `nativeInstallDispatchOptionsShim`.
7. **Manifest, package, and signature checks.** Verifies `extractNativeLibs="true"`, the
   application ID `com.google.aiedge.gallery`, `apksigner verify --print-certs`, and, when the
   stable signing keystore secret is configured, the certificate SHA-256 fingerprint. If signing
   secrets are unavailable, it warns that the APK is debug-signed.
8. **Upload artifact.** Uploads `gallery-f6-npu` APK artifact.

Successful `verify_f6_apk.py` runs print lines from its checks, including:

```text
  ok arm64-v8a only
  ok libLiteRt.so present
  ok dispatch exposes LiteRtDispatchQueryInterface
  ok compiler plugin exposes the interface, supports SM8635 and has the DUS-reject patch
  ok JNI supports compiler plugin loading and carries the F6 NOP patch
  ok SM8635 FP16 patch and dispatch options shim present
F6 NPU APK payload verified.
```

Repository records list successful CI runs for beta.4 through beta.10 in
[`F6_NPU.md`](../F6_NPU.md#status). Those runs assert packaging/configuration, not runtime
behavior.

### Manual/experimental workflows

- `.github/workflows/build_qnn_plugin.yaml` is `workflow_dispatch` only. It checks out LiteRT
  `v2.5.0`, fetches QNN 2.53 headers, applies source patches/scripts (DUS, Select, CumSum,
  RMSNorm marker, F32 elementwise, partial NPU partitioning, shared weight names, transpose/concat
  lowerings), builds `qnn_compiler_plugin` and `libLiteRt.so`, checks script markers with `grep`,
  and uploads the `qnn-compiler-plugin` artifact. It is **not** part of the APK build workflow and
  its output is not verified on device by CI.
- `.github/workflows/assemble_f6_model.yaml` is `workflow_dispatch` only. It concatenates
  `part-*` release assets, asserts exact size 1,024,721,184 and SHA-256
  `16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`, uploads the final
  model asset, and deletes the parts.
- `docs/scripts/check_links.py` is a local documentation helper that checks relative Markdown
  links, heading anchors, and non-ASCII/control characters (including hidden/bidi characters) in
  the scanned Markdown files and the checker itself. It is not wired into GitHub Actions. Run:

  ```bash
  python3 docs/scripts/check_links.py
  ```

  Current output:

  ```text
  Checked 9 Markdown files, 121 relative links, 63 anchors.
  Unicode scan: 9 Markdown files + docs/scripts/check_links.py: OK (ASCII only; no control or bidi characters).
  OK: all relative links and anchors resolve.
  ```

### Checked / not checked without a device

| Checked automatically | Not checked automatically |
| --- | --- |
| Allowlist entry mapping, size, URL, and device-group acceptance | Hexagon DSP / QNN graph execution |
| QNN/LiteRT library exact sizes and SHA-256 in the APK | Whether NPU JIT compilation succeeds for a model |
| Patch instructions at `0x5d610` (plugin) and `0x5eb414` (JNI) | Chat answer quality / KV-cache correctness on device |
| Exported dispatch/compiler interfaces and helper symbols | On-device memory, thermal behavior, LMK survival |
| Deflated native libraries, arm64-v8a only, `libLiteRt.so` present | Firmware/SELinux compatibility (kernel audit `avc: denied` is not collected by app-only logcat) |
| Manifest `extractNativeLibs="true"`, application ID, signing check | Actual model download and import in the app UI |
| Model release assembly size/SHA-256 (manual workflow) | Benchmark throughput/latency (not measured) |
| Source-built plugin compilation when manually dispatched | Qwen model NPU compile/chat (experimental/secondary; beta.10 failures; Qwen3.5 SRQ unverified with unresolved CDSP SSR/err 1003) |

## On-device verification checklist

Status reflects what is recorded in this repository. The primary path for issue #857 is
Gemma3-1B SRQ; on-device verification for beta.9/beta.10 Gemma3-1B SRQ compile, chat, and
benchmark is **still pending**. Qwen3.5 SRQ is optional experimental/secondary research, is not
required for issue #857, and is unverified on device (unresolved CDSP SSR/err 1003).

| Step | Expected evidence | Recorded status in repo |
| --- | --- | --- |
| 1. Install a fork beta APK (`com.google.aiedge.gallery`, `versionCode 60`) | App installs next to the official Gallery; package/version shown in diagnostics | Beta.9 published as pre-release; beta.10 documented as CI-built, not published as release. |
| 2. Check device/SoC | Poco F6, `soc_model=SM8635`, `arm64-v8a`; report `f6_patch=loaded+options_shim` | Helper/Dispatch code and CI hashes verified; on-device beta.9/10 pending. |
| 3. Download/import `Gemma3-1B-IT NPU` | Model file `Gemma3-1B-IT_q8_srq_sm8635.litertlm`, 1,024,721,184 bytes, SHA-256 `16430...e682`, no Hugging Face token | Allowlist/unit test and assembly workflow verification exist; on-device beta.9 download/import verification not recorded. |
| 4. Navigation drawer -> **Compile NPU model** -> select `Gemma3-1B-IT NPU` | Report `gallery-f6-diagnostics-*-npu-compile*.txt` shows `compiler_plugins_applied=1`, `qnn_contexts_created=53`, `serialized_context_bins=53`, ~2 GB in `files/npu_compile_cache_v2`, no `No compiler library dir set` | Beta.9 Termux validation produced 53 contexts/cache 2,010,186,176 bytes; on-device beta.9/beta.10 pending. Beta.7 on-device produced 27 contexts before DUS fix. |
| 5. Model settings -> **NPU** accelerator -> chat short and long prompts | Sensible answers (e.g. `What is the capital of France?` -> Paris), `f6_patch=loaded+options_shim`, no `Failed to find Qualcomm options`, no KV corruption | Beta.8 on-device output was incoherent (DUS bug); beta.9 Termux answers correct; on-device beta.9/beta.10 pending. |
| 6. Run benchmark on NPU | Benchmark completes without errors; record exact device/firmware/build and numbers | **Not measured**; no benchmark numbers are recorded in this repository. |
| 7. Save diagnostics | `Downloads/gallery-f6-diagnostics-*.txt` has device info, library hashes, compile signals/journal, logcat | Mechanism implemented and documented; attach report when reporting results. |
| 8. Optional experimental/secondary: Qwen models (not required for issue #857) | Expected current result: compile fails in QNN prepare on Maven plugin; Qwen3.5 SRQ NPU experiments are unverified with unresolved CDSP SSR/err 1003 | Beta.10 failures recorded for Qwen3-1.7B and Qwen3.5-4B; baseline README lists Qwen3.5-2B as failing (no per-op report in `F6_NPU.md`); source-built plugin not integrated. Keep Gemma3-1B SRQ as the primary path. |

### Manual test notes

- Close other heavy apps and avoid running concurrent QNN compiles; low-memory conditions can
  trigger `npu-compile-aborted`.
- Test both short and longer prompts to exercise prefill and decode, and check `Downloads` for
  reports after failures.
- On failure, follow [TROUBLESHOOTING](TROUBLESHOOTING.md) and attach the diagnostic report.

## Benchmarks

No benchmark numbers (latency, tokens/s, memory usage, thermal measurements) have been measured
and recorded in this repository. There is intentionally no `docs/BENCHMARKS.md`; do not treat
estimated or extrapolated numbers as results. The benchmark step on NPU remains part of the
manual on-device checklist.
