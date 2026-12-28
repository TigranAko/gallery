# AI Edge Gallery — Poco F6 NPU fork

> **Unofficial experimental fork.** Not affiliated with or endorsed by Google or Qualcomm.
> The upstream project is [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).
>
> **Status: beta.** Automated packaging/allowlist checks pass, and on-device diagnostics from
> beta.5–beta.8 confirmed the SM8635 FP16 patch, QNN runtime, compiler-plugin loading and NPU graph
> execution. Beta.8's dispatch options shim removed the per-run `LiteRtOptions` error, but NPU chat
> output stayed incoherent: the 2.5.0 compiler plugin's Gemma2-only `DynamicUpdateSlice` lowering
> overwrote the entire Gemma3 KV cache during decode. Beta.9 patches the compiler plugin to reject
> `DynamicUpdateSlice` (and versions the cache so the broken beta.8 cache is discarded); Termux
> validation produced 53 QNN contexts and correct answers. Beta.10 moves NPU compilation from
> Settings into a **Compile NPU model** dialog in the navigation drawer. On-device verification of
> beta.9/beta.10 NPU compile (Gemma3-1B SRQ), chat and benchmark is still required, and NPU
> compilation of other `.litertlm` models (Qwen3-1.7B, Qwen3.5-2B/4B) still fails in QNN prepare
> on the Maven plugin (see [F6_NPU.md](F6_NPU.md)). Treat this branch as an experiment.

[![Build Android APK](https://github.com/TigranAko/gallery/actions/workflows/build_android.yaml/badge.svg?branch=f6-npu)](https://github.com/TigranAko/gallery/actions/workflows/build_android.yaml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## What this fork adds

The upstream Gallery does not expose the Qualcomm Hexagon NPU on SM8635 (Snapdragon 8s Gen 3,
Poco F6). This branch adds it experimentally:

| Component | Version / source |
| --- | --- |
| Upstream base | Gallery tag `1.0.23` |
| LiteRT-LM | `0.21.0` Android JNI, patched by `scripts/patch_f6_litertlm_jni.py` |
| LiteRT NPU runtime | `2.5.0` Qualcomm compiler plugin (DUS-reject patched) + dispatch |
| Qualcomm QNN | `2.53.0`, Hexagon V73 libraries including `libQnnHtpPrepare.so` |
| SM8635 helper | `libf6npu_patch.so` (QNN 2.53 SM8635 FP16 capability + dispatch options shim) |
| Model | `Gemma3-1B-IT_q8_srq_sm8635.litertlm`, 1,024,721,184 bytes |
| Model source | GitHub Release [`f6-npu-models-v1`](https://github.com/TigranAko/gallery/releases/tag/f6-npu-models-v1) |
| Allowlist | `sm8635` added to the `qualcomm_hexagon_v73` device-requirement group |

The SM8635 model has no embedded QNN contexts; it is JIT-compiled on the phone with
**Compile NPU model** from the navigation drawer. The model is distributed without a Hugging Face token.
Its SHA-256 is
`16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`.

### Why beta.6 patches LiteRT-LM

LiteRT-LM `0.21.0`'s Android JNI passes `nativeLibraryDir` to `SetLitertDispatchLibDir(...)` but
never calls `SetLitertCompilerLibDir(...)`. Without a compiler-plugin directory LiteRT logs
`No compiler library dir set` and silently runs the model on the CPU. The CI workflow downloads
the official `litertlm-android-0.21.0.aar`, verifies its SHA-256, NOPs the single conditional
branch at `0x5eb414` in `liblitertlm_jni.so` so the existing fallback reuses the dispatch
directory as the compiler-plugin directory, and installs the patched AAR into a local Maven
repository. `scripts/verify_f6_apk.py` checks the patched JNI hash and the NOP instruction in the
final APK.

### Why beta.8 patches dispatch run options

Beta.7 diagnosed a separate runtime failure after successful NPU compilation and context loading:
LiteRT-LM `0.21.0` supplies per-run `LiteRtOptions` to the compiled model without a Qualcomm
options payload. Qualcomm dispatch `2.5.0` rejects those options with
`Failed to find Qualcomm options in LiteRtOptions` / `kLiteRtStatusErrorNotFound` (6), so the
`DELEGATE` node fails its invoke even though the JIT-compiled QNN contexts are valid. LiteRT's
dispatch delegate is designed to keep compile-time options when the dispatch backend reports
`kLiteRtStatusErrorUnsupported` (5). Beta.8 expands `libf6npu_patch.so` to replace the
`invocation_context_set_options` entry in the loaded dispatch interface table with a shim that
downgrades status 6 to 5 and retries nothing, matching the workaround previously validated in
Termux. `F6NpuPatch.status()` reports `loaded+options_shim` in diagnostics when installed.

### Why beta.9 patches the compiler plugin (KV-cache fix)

Beta.8 revealed that NPU chat on Gemma3-1B SRQ produced incoherent answers even after the options
shim. Comparing NPU and CPU decode KV caches proved the root cause: LiteRT NPU runtime `2.5.0`'s
`BuildDynamicUpdateSliceOp` implements a Gemma2-only lowering assuming the KV time axis is dim 1.
Gemma3 uses dim 2 for K `[1,1,1280,256]` and dim 3 for V `[1,1,256,1280]`, so the decode graph
filled all 1280 KV positions with the last token (and prefill fell back to CPU after QNN error
`3110`). Beta.9 patches the plugin at `0x5d610` (`b.ne 0x5d724` → `b 0x5d724`) via
`scripts/patch_f6_qnn_plugin.py`, making `DynamicUpdateSlice` always take the error path so the
correct TFLite CPU kernel performs the KV update. This applies to any `.litertlm` model. In Termux
the patched plugin compiled Gemma3-1B SRQ into 53 QNN contexts (2,010,186,176-byte cache) and
answered plain, one-word and number-list prompts correctly; decode updated only KV position 0.
Because beta.8's cache contains the broken 27-context decode graph, beta.9 moves the cache to
`files/npu_compile_cache_v2` and deletes the stale `files/npu_compile_cache` on first launch.

## Install the beta

1. Download the latest beta APK from [Releases](../../releases) or from the `gallery-f6-npu`
   artifact of the latest successful
   [Build Android APK](https://github.com/TigranAko/gallery/blob/f6-npu/.github/workflows/build_android.yaml)
   run on branch `f6-npu`.
2. Allow installation from your browser or file manager.
3. Open the new **Edge Gallery** (package `com.google.aiedge.gallery`). It installs next to the
   official app (`com.google.ai.edge.gallery`).

Only `arm64-v8a` is packaged. Release builds are signed with the stable GitHub Actions signing key
(`F6_KEYSTORE_BASE64` secret); if that secret is unavailable, CI falls back to a debug signature
and warns in the log.

## Test it

1. Close other heavy apps and make sure plenty of RAM is free.
2. Open **Gemma3-1B-IT NPU** and download/import `Gemma3-1B-IT_q8_srq_sm8635.litertlm`
   (~977 MiB). The allowlist points SM8635 at the GitHub Release asset; no Hugging Face token is
   needed.
3. Open **Compile NPU model** from the navigation drawer, select `Gemma3-1B-IT NPU` and start
   compilation. The report in `Downloads/gallery-f6-diagnostics-*-npu-compile*.txt` must show
   `compiler_plugins_applied=1`, 53 QNN contexts, 53 serialized context binaries and about 2 GB of
   cache files in `files/npu_compile_cache_v2`; `No compiler library dir set` and plugin failures
   are treated as failures.
4. In the model settings choose the **NPU** accelerator, start a chat and test short and long
   prompts. If initialization fails, use **Settings → Save diagnostic logs** and inspect
   `Downloads/gallery-f6-diagnostics-*.txt`.
5. Run the benchmark on NPU and confirm it completes without errors.

### Known risks and limitations

- Beta.9 fixed the KV-cache bug in Termux (53 contexts, correct answers, KV updated only at
  position 0), but on-device NPU compile, chat and benchmark verification is still pending. If a
  compile process dies, the next launch automatically saves a `npu-compile-aborted` report with the
  compile journal and native crash marker to `Downloads`.
- `libf6npu_patch.so` flips the SM8635 FP16 capability byte at `+0x2d` in the pinned QNN `2.53.0`
  `libQnnHtpPrepare.so`. It is version-specific: do not update QNN without revalidating the offset
  and library hash. The APK verifier pins the exact QNN library hashes.
- QNN `2.53.0` marks SM8635 as non-FP16 in its `SocInfo` table; without the patch the offline
  validator rejects float/INT16 ops with `error=3110` and the compiler plugin falls back to CPU.
- Some firmware/SELinux policies may deny access to vendor DSP/sysfs paths. The app records
  `avc: denied` lines in its diagnostics; if the NPU runtime cannot load on such firmware, use
  the CPU backend.
- A 4B model (e.g. Qwen3.5-4B) may not fit a 12 GB phone as an on-device JIT compile.
- Do not run other heavy apps or QNN compiles while compiling a model in the app. A full 1B
  compile can consume several GB of RAM/IOVA and trigger the Android low-memory killer.
- The model and QNN runtime remain subject to their own licenses/terms.

## Automated checks

CI runs without a device and verifies:

- `F6NpuAllowlistTest` parses the real `model_allowlists/1_0_23.json`, checks the SM8635 SRQ model
  mapping and checks that `qualcomm_hexagon_v73` accepts SM8635/SM8550 and rejects unrelated SoCs.
- `scripts/verify_f6_apk.py` checks exact sizes/SHA-256 of the QNN V73/Prepare libraries, the
  DUS-reject patched compiler plugin (including the patched instruction at `0x5d610`), dispatch
  library, patched LiteRT-LM JNI, `libf6npu_patch.so`, exported interfaces, SM8635 support in the
  plugin, compressed native libraries and `arm64-v8a`-only packaging.
- The workflow also checks `extractNativeLibs="true"`, the application ID and the APK signature.

These checks catch allowlist, patching and packaging regressions; they cannot execute the Hexagon
DSP. Real on-device verification is still required.

## Build

The workflow is public at
[`.github/workflows/build_android.yaml`](https://github.com/TigranAko/gallery/blob/f6-npu/.github/workflows/build_android.yaml)
on branch `f6-npu`:

```bash
gh workflow run build_android.yaml --ref f6-npu -R TigranAko/gallery
gh run download <run-id> -R TigranAko/gallery -n gallery-f6-npu
```

See [F6_NPU.md](F6_NPU.md) for implementation details and the latest on-device results.

## Upstream and license

The `main` branch is an unmodified mirror of upstream. This fork's code is distributed under the
Apache License 2.0, like the upstream project. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The APK also contains third-party components: LiteRT/LiteRT-LM (Apache 2.0), Qualcomm QNN runtime
libraries (Qualcomm terms), and optionally downloaded Gemma model weights (Gemma Terms of Use).
