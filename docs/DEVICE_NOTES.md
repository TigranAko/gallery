# Device notes - Poco F6 (SM8635, Hexagon v73)

> **Scope.** This fork targets one device: the Poco F6 with SM8635 and Hexagon v73. It is not a
> universal Android NPU build. Other devices, SoCs, Android versions, and firmware are unsupported
> and unverified. See the [compatibility checklist](../README.md#compatibility-checklist) and the
> disclaimer in the [README](../README.md#scope-and-status).

Related documents: [README](../README.md) | [BENCHMARKS](BENCHMARKS.md) |
[DECISIONS](DECISIONS.md) | [TROUBLESHOOTING](TROUBLESHOOTING.md) | [TESTING](TESTING.md) |
[F6_NPU.md](../F6_NPU.md)

## Target hardware and OS

| Item | Value in this repository | Status |
| --- | --- | --- |
| Device | Poco F6 | The only target; not universal. |
| SoC | `SM8635` | `F6NpuPatch` checks `Build.SOC_MODEL` equals `SM8635` (case-insensitive) and API level >= 31. |
| NPU | Qualcomm Hexagon v73 | QNN V73 libraries are packaged. |
| VTCM | 4 MB | SM8550 precompiled contexts requesting 8 MB fail on SM8635 (QNN context error `5005`). |
| Reported test phone | Android 16, 12 GB RAM | From the handoff notes; not enforced by code and not a compatibility guarantee. |
| Android build targets | `minSdk 31`, `targetSdk 37`, `compileSdk 37` | From `Android/src/app/build.gradle.kts` and the CI workflow. |
| APK ABI | `arm64-v8a` only | Other ABIs are not packaged. |
| App identity | `com.google.aiedge.gallery`, versionName `1.0.23`, versionCode `60` | Installs next to the official `com.google.ai.edge.gallery` app. |

The handoff notes also list `Qwen3_1.7B.litertlm`, `Qwen3.5-2B_int8.litertlm`, and
`Qwen3.5-4B_int8.litertlm` under `/storage/emulated/0/Documents/llms/` for manual compile tests.
Those files are external experimental/secondary test inputs, not repository assets or
allowlisted NPU models. The primary path for issue #857 is Gemma3-1B SRQ; Qwen3.5 SRQ on NPU is
experimental, not verified on device, and has an unresolved CDSP SSR/err 1003.

## Runtime stack

| Component | Version | Notes |
| --- | --- | --- |
| Upstream Gallery base | `1.0.23` | `main` is an unmodified upstream mirror; `f6-npu` is the default fork branch. |
| LiteRT-LM Android AAR | `0.21.0` | CI downloads the official AAR, verifies its SHA-256, patches `liblitertlm_jni.so`, and installs the patched AAR into a local Maven repository. |
| LiteRT NPU runtime Qualcomm | `2.5.0` | Maven AAR with `libLiteRtCompilerPlugin_Qualcomm.so` and `libLiteRtDispatch_Qualcomm.so`; the plugin is patched at build time. |
| Qualcomm QNN | `2.53.0` | Android AAR with `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV73Skel.so`, `libQnnHtpV73Stub.so`, `libQnnSystem.so`. |
| SM8635 helper | `libf6npu_patch.so` | Built from `Android/src/app/src/main/cpp/f6_npu_patch.c` by `scripts/build_f6_npu_patch.sh`. |
| Compiler plugin in the APK | Maven plugin with DUS-reject patch | The release APK workflow still uses the patched `litert-npu-runtime-qualcomm-2.5.0.aar`. The source-built plugin from `build_qnn_plugin.yaml` is experimental and not integrated. |
| Persistent NPU cache | `files/npu_compile_cache_v2` | Per-device, app-owned, and not shipped in the APK. Shared by compile and NPU chat; users must compile locally with **Compile NPU model**. The legacy `files/npu_compile_cache` directory is deleted on first launch. |

Pinned native library sizes and SHA-256 values in `scripts/verify_f6_apk.py` (checked in the final
APK):

| Library (under `lib/arm64-v8a/`) | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `libLiteRtCompilerPlugin_Qualcomm.so` | 969,880 | `cfed95f0700a948d7c5b059548258d04fd37f969830413960323dd8be5bd47d0` |
| `libLiteRtDispatch_Qualcomm.so` | 494,744 | `fd9bf0a5f08ead80557e8a51f29381abdec750e3db49f18985354a0b5cde126e` |
| `libQnnHtp.so` | 5,124,472 | `327c4d8d0fde344f179e01a45d5f1a87ceb8b2781dc832ee40a16b00ad6354a3` |
| `libQnnHtpPrepare.so` | 91,626,448 | `76c4c6aebd2a8b2d1b124c883204fec671eb3b8294a9efe95f47b60198a54757` |
| `libQnnHtpV73Skel.so` | 20,852,764 | `ca2a2b232060b49d521db80ec76ab32bb8e3485975ae4e1858f6fc4bc3985e9c` |
| `libQnnHtpV73Stub.so` | 816,224 | `7398b503abec7f3d8b835cdb06787c8e253b7e6527ed1926d7a5bcd969ac27cb` |
| `libQnnSystem.so` | 4,319,464 | `edb7a38e50fb1351aa45a21150bf7b21f04ee9ff1276d4e420c23d5462141de3` |
| `liblitertlm_jni.so` (patched) | 10,005,600 | `2ea5629b44237769c11d23e4db0b03418aab0ee2ed42d1f9b91a64e953d9c82a` |
| `libf6npu_patch.so` | 16,080 | `1848ff2f7c0dbbe5dfa9bcf8cb3a2bd63bfa79a5c18fe0242b38f3946e1ef10e` |

`libLiteRt.so` is supplied transitively by the LiteRT-LM AAR; `verify_f6_apk.py` checks its
presence but not a fixed hash. The pinned Maven AAR hashes (from the workflow and patch scripts)
are:

| Input | SHA-256 |
| --- | --- |
| `litert-npu-runtime-qualcomm-2.5.0.aar` | `f7901259ad8889111fbeb62dc3ed5157345139eef66221f89afb2607ef7acdc2` |
| `qnn-runtime-2.53.0.aar` | `19145be81c2a0d9d067a8b9570dbda29686946757f482337cff25fd8126bccb7` |
| `litertlm-android-0.21.0.aar` (official source AAR) | `d1a875b6087d9eacbc9bc08a8e516f3a4165184ab65b0a31cb4dfc22f086650b` |

Build-time binary patches, verified by script and APK checks:

| Binary | Patch |
| --- | --- |
| `liblitertlm_jni.so` | NOP at offset `0x5eb414` (replaces a conditional branch) so `nativeLibraryDir` is always passed as the compiler-plugin directory. |
| `libLiteRtCompilerPlugin_Qualcomm.so` | Branch at `0x5d610` changed from `b.ne 0x5d724` to `b 0x5d724` so `DynamicUpdateSlice` always takes the error path and stays on the TFLite CPU kernel. |
| `libQnnHtpPrepare.so` (in memory) | `libf6npu_patch.so` flips the SM8635 `SocInfo` FP16 capability byte at `+0x2d` (`0` -> `1`) before QNN initialization. |
| `libLiteRtDispatch_Qualcomm.so` interface | `libf6npu_patch.so` replaces the `invocation_context_set_options` slot with a shim that maps status `6` (`NotFound`) to `5` (`Unsupported`). |

These offsets and hashes are version-specific. Do not update QNN, LiteRT-LM, or the NPU runtime
without revalidating them. See [DECISIONS](DECISIONS.md) for why each patch exists.

## Models and allowlist

`model_allowlists/1_0_23.json` defines the `Gemma3-1B-IT NPU` model with
`deviceRequirement = "qualcomm_hexagon_v73"` and per-SoC files. The SM8635 Gemma3-1B SRQ entry
is the primary path for upstream
[issue #857](https://github.com/google-ai-edge/gallery/issues/857):

| SoC | Model file | Size (bytes) | Source | Notes |
| --- | --- | ---: | --- | --- |
| `sm8635` (Poco F6) | `Gemma3-1B-IT_q8_srq_sm8635.litertlm` | 1,024,721,184 | GitHub Release [`f6-npu-models-v1`](https://github.com/TigranAko/gallery/releases/tag/f6-npu-models-v1) | No Hugging Face token needed; no embedded QNN contexts; JIT-compiled on device. SHA-256 `16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`. |
| `sm8550` | `Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm` | 690,143,232 | ModelScope mirror | Precompiled QNN contexts request 8 MB VTCM; **not usable on SM8635**. Beta.1/beta.2 release notes record SHA-256 `29426fd343eaeac9d54d67ca2bf72fce8c1f0cce947757e5e9c8009bcf5e72af`. |

The `qualcomm_hexagon_v73` device group lists `sm8550`, `sm8550p`, and `sm8635`. This fork only
validates the SM8635 path; SM8550/SM8550p are present in the group from the upstream model entry
and are not a support claim for this fork.

Relevant excerpt from `model_allowlists/1_0_23.json` (metadata fields not needed for SoC
selection are omitted; the upstream file is parsed by Gson in lenient mode and contains trailing
commas, so a strict JSON parser may reject the full file):

```json
    {
      "name": "Gemma3-1B-IT NPU",
      "modelId": "litert-community/Gemma3-1B-IT",
      "modelFile": "Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm",
      "sizeInBytes": 690143232,
      "defaultConfig": {
        "maxTokens": 1024,
        "accelerators": "npu"
      },
      "deviceRequirement": "qualcomm_hexagon_v73",
      "socToModelFiles": {
        "sm8550": {
          "modelFile": "Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm",
          "url": "https://modelscope.cn/models/litert-community/Gemma3-1B-IT/resolve/main/Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm",
          "sizeInBytes": 690143232
        },
        "sm8635": {
          "modelFile": "Gemma3-1B-IT_q8_srq_sm8635.litertlm",
          "url": "https://github.com/TigranAko/gallery/releases/download/f6-npu-models-v1/Gemma3-1B-IT_q8_srq_sm8635.litertlm",
          "sizeInBytes": 1024721184
        }
      }
    }
```

The `model_allowlists/1_0_23.json` description text still refers to
`Settings -> Compile model for this NPU`. Since beta.10, the actual UI is **Compile NPU model** in
the navigation drawer. The allowlist description was not changed by this documentation work.

The same fork beta.10 allowlist includes `Gemma-4-E2B-it` (`gemma-4-E2B-it.litertlm`,
2,588,147,712 bytes, `modelId` `litert-community/gemma-4-E2B-it-litert-lm`, commit
`6e5c4f1e395deb959c494953478fa5cec4b8008f`) with default config `accelerators: "gpu,cpu"`,
`visionAccelerator: "gpu"`, and `maxTokens: 4000`. The app fetches the allowlist from the fork's
`f6-npu` branch, and the Hugging Face model file is public. In the beta.10 app the model declares
`accelerators=GPU/CPU` and `supports_npu=false`, so AI Chat settings offer only GPU and CPU, yet
**Compile NPU model** allows compiling it. The NPU cache is per-device and not shipped in the APK;
users must compile locally via **Compile NPU model**. Fork decision
[D11](DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models) adds NPU as an extra,
opt-in, non-default accelerator on SM8635 only for all LiteRT-LM `.litertlm` models (allowlist and
imported), preserving existing order/default and `visionAccelerator`; models already declaring NPU
keep their order. The compile dialog labels models made eligible by the override as
`NPU allowed (F6 override)` rather than `NPU not declared`. Other SoCs are unchanged and out of
scope.

The large model asset is assembled from release parts by
`.github/workflows/assemble_f6_model.yaml`, which concatenates `part-*` assets, checks the exact
size and SHA-256 above, uploads the final asset, and deletes the parts.

## Firmware and hardware limitations

- **Firmware/SELinux is not pinned or verified.** Some firmware/SELinux policies may deny access to
  vendor DSP/sysfs paths. The app's diagnostics capture only this app's own logcat
  (`logcat ... --pid=<app pid>`); they do not collect kernel audit `avc: denied` records. Check
  those separately with `adb logcat` or kernel logs if needed. If the NPU runtime cannot load on
  such firmware, use the CPU backend and attach the diagnostic report to a bug report. No
  unsigned-PD-specific code or workaround is present in this repository.
- **VTCM size matters.** SM8635 has 4 MB VTCM. Precompiled SM8550 artifacts request 8 MB and fail
  with `Request feature vtcm size with value 8388608 unsupported`, `Failed to create context from
  binary with err 0x138d`, and `Failed to create QNN context: 5005`.
- **QNN 2.53 FP16 metadata is wrong for SM8635.** QNN marks SM8635 as non-FP16; without the
  runtime helper patch, the offline validator rejects float/INT16 ops with `error=3110` and the
  plugin falls back to CPU. The helper must be loaded before any NPU engine is created.
- **Memory and thermal pressure.** The compile UI says: "The first compile can take 1-10 minutes
  and several GB of RAM; close other apps and keep the app in the foreground notification while it
  compiles (you can turn the screen off)." `F6_NPU.md` notes that a full 1B compile can consume
  ~9 GB RAM/IOVA and trigger the Android low-memory killer. Close other heavy apps and do not run
  concurrent QNN compiles. The local `scripts/guard_npu_run.py` helper exists for Termux-side
  heavy tests with thermal/memory limits; it is not part of the APK.
- **4B models may not fit; Qwen is experimental/secondary.** `F6_NPU.md` notes that a 4B model
  such as Qwen3.5-4B has no ready-made SM8635 NPU artifact and may not fit a 12 GB phone as an
  on-device JIT compile. Qwen3.5 SRQ on NPU is experimental, not required for issue #857, and
  unverified on device (unresolved CDSP SSR/err 1003).
- **No controlled benchmark data.** Observed beta.9/beta.10 short-prompt UI latencies and compile
  reports on one Poco F6 are recorded in [BENCHMARKS](BENCHMARKS.md); no controlled benchmark,
  token throughput, thermal, or long-prompt data has been measured.

## On-device observations (beta.9/beta.10)

The primary Gemma3-1B SRQ path now has on-device evidence from one Poco F6 (SM8635, reported
Android 16 / 12 GB RAM), stored outside git:

- Beta.9 JIT compile report `gallery-f6-diagnostics-20261226-083923-npu-compile.txt`: success in
  120,607 ms (`elapsed_engine_ms=119,459`), `f6_patch=loaded+options_shim`,
  `compiler_plugins_applied=1`, 53 QNN contexts, 52 serialized context binaries, cache
  2,010,186,176 bytes (1,918 MB), `cached_model_hit=false`.
- Beta.10 compile report `gallery-f6-diagnostics-20261227-182811-npu-compile.txt`: cache hit in
  6,422 ms (`elapsed_engine_ms=4,795`), 53 QNN contexts, `cached_model_hit=true`,
  `f6_patch=loaded+options_shim`.
- Beta.9 chat screenshot `screenshot_2.jpg` (2026-12-26 08:42:29) and beta.10 chat screenshot
  `screenshot_1.jpg` (2026-12-27 18:30:51) show correct Russian answers with the NPU accelerator:
  observed UI timings 3.3 s and 2.6 s (beta.9) and 4.7 s (beta.10), versus 1.4 min and 1.5 min
  for CPU answers shown in the same screenshots.

These are observed UI timings on short prompts, not a controlled benchmark, and do not cover
other devices/firmware, longer prompts, thermal behavior, or Qwen models. Older Qwen3_1.7B
screenshots from December 23/24 remain historical/unverified and are not evidence for this
build. See [BENCHMARKS](BENCHMARKS.md) and [TESTING](TESTING.md#on-device-verification-checklist).

### Gemma-4-E2B-it NPU compile/cache observations (2027-01-02)

Additional on-device beta.10 reports (`app=1.0.23 (60) fork=f6-npu`) record Gemma-4-E2B-it
compilation on the same Poco F6 with `soc=SM8635`, `f6_patch=loaded+options_shim`, LiteRT-LM
0.21.0, LiteRT NPU 2.5.0, QNN 2.53.0, `max_tokens=4000`, `target_name=Gemma-4-E2B-it`,
`target_size_bytes=2588147712`, and model path under
`Android/data/.../Gemma_4_E2B_it/6e5c4f1e395deb959c494953478fa5cec4b8008f/gemma-4-E2B-it.litertlm`:

- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162135-npu-compile.txt`:
  first JIT compile succeeded in `elapsed_ms=100995` (~101 s, `elapsed_engine_ms=100163`) with
  1 compiler plugin, 4 QNN contexts, 4 context binaries, and cache 5 files / 3,242 MB total
  (4 new files, 1,325 MB; `cache_bytes=3398738448`, `cache_files_total=5`, `new_cache_files=4`).
- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162455-npu-compile.txt`:
  cache hit in `elapsed_ms=59747` (~60 s, `elapsed_engine_ms=58901`) with `new_cache_files=0` and
  `cache_files_total=5`; LiteRT loaded the compiled model without recompiling.
- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162255-npu-compile-aborted.txt`
  is an aborted report and is not a successful measurement.

The model declares `accelerators=GPU/CPU supports_npu=false`, and AI Chat settings offer only
GPU/CPU while **Compile NPU model** compiles it. These are observed compile/cache timings, not
token throughput or generation benchmarks. On-device inference for Gemma-4-E2B-it is not yet
verified. The NPU cache is per-device and must be compiled locally with **Compile NPU model**;
the fork decision for the SM8635-only opt-in override is
[D11](DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models).

## Diagnostics to inspect

- **Settings -> Save diagnostic logs** writes
  `Downloads/Gallery-F6-NPU/logs/gallery-f6-diagnostics-<timestamp>-<reason>.txt` via MediaStore (no `adb` needed).
- Reports start with the literal header `Gallery F6 NPU diagnostics` and contain the sections
  `== Device ==`, `== Native libraries ==`, `== Key library hashes ==`,
  `== NPU compile journal ==`, `== Native crash markers ==`, and `== Logcat (this app only) ==`.
  The app line is formatted as `app=<versionName> (<versionCode>) fork=f6-npu`; current builds
  report `app=1.0.23 (60) fork=f6-npu`.
- Compile reports use reasons `npu-compile`, `npu-compile-failed`, or `npu-compile-aborted`
  (the last is generated on the next launch if a previous compile did not finish cleanly).
- Reports include device/SoC/Android/ABI info, memory, native library sizes and SHA-256 hashes,
  compile signals (`compiler_plugins_applied`, `qnn_contexts_created`,
  `serialized_context_bins`, `no_compiler_library_dir_set`, failed ops, `QnnGraph_finalize`
  status), the compile journal, native crash markers, and the app's own recent logcat.

See [TROUBLESHOOTING](TROUBLESHOOTING.md) for symptom-to-fix steps.
