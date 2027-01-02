# AI Edge Gallery - Poco F6 (SM8635) NPU fork

> **Unofficial experimental fork.** Not affiliated with or endorsed by Google, Qualcomm, or Xiaomi.
> The upstream project is [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery).

[![Build Android APK](https://github.com/TigranAko/gallery/actions/workflows/build_android.yaml/badge.svg?branch=f6-npu)](https://github.com/TigranAko/gallery/actions/workflows/build_android.yaml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Status: beta](https://img.shields.io/badge/status-beta-yellow)](#scope-and-status)
[![Target: Poco F6 / SM8635 / Hexagon v73](https://img.shields.io/badge/target-Poco%20F6%20%2F%20SM8635%20%2F%20Hexagon%20v73-blue)](docs/DEVICE_NOTES.md)

An experimental fork of Google AI Edge Gallery that adds experimental Qualcomm Hexagon v73 NPU
support for the **Poco F6 (SM8635)**. It is a beta-quality, single-device investigation, not a
general-purpose NPU build of Gallery.

**Primary path for closing upstream issue
[#857](https://github.com/google-ai-edge/gallery/issues/857).** Work to close the SM8635 / Poco F6
NPU support request targets the **Gemma3-1B SRQ** model
(`Gemma3-1B-IT_q8_srq_sm8635.litertlm`). On-device beta.9/beta.10 compile and chat on the physical
Poco F6 are now recorded: beta.9 JIT-compiled the model in 120.6 s (53 QNN contexts, 52 context
binaries, 2,010,186,176-byte cache), beta.10 reused the cache in 6.4 s, and observed short-prompt
NPU answers were correct and fluent in 2.6-4.7 s (CPU UI timings in the same screenshots were
1.4-1.5 min). Those are single-device observed UI latencies, not a controlled benchmark; see
[docs/BENCHMARKS.md](docs/BENCHMARKS.md). Qwen3.5 SRQ work is experimental and secondary, is not
required for issue #857, and is not verified on device; Qwen3.5 SRQ NPU experiments have an
unresolved CDSP subsystem restart (SSR) / error 1003.

## Scope and status

> **One tested target, not a universal NPU build.** This fork targets the Poco F6 (SM8635,
> Hexagon v73, 4 MB VTCM) only. Other phones, SoCs, Android builds, and firmware versions are not
> supported or verified. The allowlist also accepts SM8550/SM8550p for the upstream model entry,
> but this fork's NPU patches and validation were done for SM8635 only. Do not expect other
> devices or firmware to work; see the disclaimer below.

**Confirmed in this repository**

- Automated checks verify the allowlist, patched native library hashes and instructions, APK
  packaging, application ID, and signing configuration. These checks do not run on a phone.
  See [docs/TESTING.md](docs/TESTING.md) and [`F6_NPU.md`](F6_NPU.md#status).
- The repository records on-device diagnostic results for beta.4 through beta.8: the SM8550
  precompiled model failed on SM8635 (8 MB VTCM request), the compiler plugin later loaded and
  compiled 27 QNN contexts, and NPU chat failed first on per-run `LiteRtOptions` and then produced
  incoherent output because of corrupted Gemma3 KV cache updates.
- Beta.9's `DynamicUpdateSlice` (DUS) reject patch was validated in Termux: 53 QNN contexts,
  correct plain/one-word/number-list answers, and KV updates limited to the requested position.
- On-device beta.9/beta.10 evidence for Gemma3-1B SRQ is recorded in local
  `Downloads/Gallery-F6-NPU/logs` reports and screenshots (kept outside git): beta.9 report
  `gallery-f6-diagnostics-20261226-083923-npu-compile.txt` shows a successful JIT compile in
  120,607 ms with 1 plugin applied, 53 QNN contexts, 52 serialized context binaries, and a
  2,010,186,176-byte cache; beta.10 report
  `gallery-f6-diagnostics-20261227-182811-npu-compile.txt` shows a cache hit in 6,422 ms
  (`elapsed_engine_ms=4795`), 53 QNN contexts, and `f6_patch=loaded+options_shim`. User screenshots
  from 2026-12-26 (beta.9) and 2026-12-27 (beta.10) show correct Russian answers with the NPU
  accelerator enabled and observed UI timings of 2.6-4.7 s on NPU versus 1.4-1.5 min on CPU.
  These are observed UI timings on one device, not a controlled benchmark; see
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- The SM8635 model `Gemma3-1B-IT_q8_srq_sm8635.litertlm` is published in the
  [`f6-npu-models-v1`](https://github.com/TigranAko/gallery/releases/tag/f6-npu-models-v1)
  release without a Hugging Face token. Its size is asserted by the allowlist test, and its size
  and SHA-256 are pinned by the model assembly workflow.
- Beta.10 is present in the branch: the **Compile NPU model** dialog moved from Settings to the
  navigation drawer. It is published as pre-release `v1.0.23-f6-npu-beta.10` with the CI-built
  APK (`app-release.apk`, SHA-256
  `933ebef00147fd9cc254133fbf452ce71a865c7aa9011b724e86a27dee5e8888`). The branch also contains
  experimental source-built QNN compiler plugin tooling and workflows that are **not** integrated
  into the APK build.
- On-device beta.10 Gemma-4-E2B-it NPU compile/cache observations (2027-01-02) are recorded in
  local `Downloads/Gallery-F6-NPU/logs` reports outside git: first JIT compile in 100,995 ms
  (~101 s; 1 compiler
  plugin, 4 QNN contexts, 4 context binaries; 4 new cache files, 1,325 MB; 5 cache files total,
  3,398,738,448 bytes / 3,242 MB) and a cache hit in 59,747 ms (~60 s; `new_cache_files=0`, 5
  cache files). These are observed compile/cache timings, not token throughput or generation
  benchmarks. The model declares `accelerators=GPU/CPU`, `supports_npu=false`; AI Chat settings
  offer only GPU/CPU, yet **Compile NPU model** allows compiling it. The fork beta.10 allowlist
  includes Gemma-4-E2B-it with `accelerators: gpu,cpu`, the app fetches the allowlist from the
  fork's `f6-npu` branch, and the Hugging Face file is public. The NPU cache is per-device and
  not shipped in the APK. On-device inference for Gemma-4-E2B-it is not yet verified. See
  [D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models).
- Post-beta.10 `f6-npu` commits add the SM8635 runtime override, fix the
  `Key Visual token budget is missing in the map` settings crash
  ([D13](docs/DECISIONS.md#d13-config-dialog-missing-key-crash-for-dynamically-added-configs)),
  and move app diagnostic reports to `Downloads/Gallery-F6-NPU/logs/`
  ([D12](docs/DECISIONS.md#d12-diagnostics-and-release-downloads-layout)); local release/CI APKs
  are kept under `Downloads/Gallery-F6-NPU/releases/`. GitHub Actions run `53308099188` (commit
  `d0ec0687`) passed build, F6 unit tests, APK payload verification, and stable signing checks.
  The CI APK is 176,471,233 bytes (SHA-256
  `e0e81badca3333451b51d70cd95e985ab043c035179f6329216360ce3cf97d68`), saved as
  `Downloads/Gallery-F6-NPU/releases/gallery-f6-npu-d0ec0687.apk`. On-device re-test of the
  rebuilt APK is pending.

**Still pending or unverified**

- No controlled benchmark has been run. Only observed UI latencies (2.6-4.7 s NPU vs 1.4-1.5 min
  CPU on short Russian prompts) and compile/cache reports are recorded; there are no token counts,
  repeated trials, tokens/s, thermal, memory, or long-prompt measurements. The Gemma-4-E2B-it
  JIT/cache-hit timings are observed compile/cache timings, not token throughput or generation
  benchmarks. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- On-device inference for Gemma-4-E2B-it and other models made eligible only by the SM8635 runtime
  NPU override is not yet verified; only compile/cache behavior has been observed, and it remains
  experimental. The override decision (SM8635 only, extra opt-in NPU appended without changing the
  default or `visionAccelerator`, models already declaring NPU keep their order, compile dialog
  label `NPU allowed (F6 override)`, other SoCs unchanged) is recorded in
  [D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models).
- The settings crash fix ([D13](docs/DECISIONS.md#d13-config-dialog-missing-key-crash-for-dynamically-added-configs))
  and saving new diagnostics under `Downloads/Gallery-F6-NPU/logs/`
  ([D12](docs/DECISIONS.md#d12-diagnostics-and-release-downloads-layout)) passed CI unit/build
  checks but still require on-device verification with the rebuilt APK.
- On-device evidence covers one device/firmware (Poco F6, SM8635, reported Android 16 / 12 GB RAM)
  and short prompts. Other devices, firmware, longer prompts, and sustained generation are not
  verified. Gemma3-1B SRQ remains the primary path for issue #857.
- Qwen3.5 SRQ work is experimental and secondary, not required for issue #857, and not verified
  on device. Qwen3.5 SRQ NPU experiments have an unresolved CDSP subsystem restart (SSR) / error
  1003.
- NPU compilation of other `.litertlm` models fails in QNN prepare on the Maven plugin used by the
  APK. Recorded beta.10 reports cover Qwen3-1.7B and Qwen3.5-4B; the baseline README at `9635dd39`
  also listed Qwen3.5-2B as failing, though `F6_NPU.md` has no per-op failure record for 2B. See
  [What to expect and known limitations](#what-to-expect-and-known-limitations) and
  [docs/DECISIONS.md](docs/DECISIONS.md#d9-qwen-model-compile-failures).
- Firmware and SELinux behavior, thermal behavior, and any other device/firmware combination
  require on-device verification.

**Release state in this branch**

- The latest published GitHub pre-release is `v1.0.23-f6-npu-beta.10` (target commit
  `3c334521`, APK asset `app-release.apk`, SHA-256
  `933ebef00147fd9cc254133fbf452ce71a865c7aa9011b724e86a27dee5e8888`; earlier pre-releases:
  beta.9, beta.8, beta.6; draft beta.2; see
  [Releases](https://github.com/TigranAko/gallery/releases)). It is built by CI run
  `51909230508` from commit `3c334521` on branch `f6-npu`.
- Both beta.9 and beta.10 use `versionName 1.0.23` and `versionCode = 60`, so use the published
  release tag/asset hash and the compile UI (drawer dialog in beta.10) to identify the build.
- The current `f6-npu` branch also carries manual/experimental source-built plugin changes
  (`build_qnn_plugin.yaml` and related scripts). The release APK workflow still downloads and
  patches the Maven plugin.

### Compatibility checklist

| Item | Requirement / value in this repository |
| --- | --- |
| Device | Poco F6 only tested target; not a universal fork. |
| SoC / NPU | `SM8635` (checked case-insensitively via `Build.SOC_MODEL`), Hexagon v73, 4 MB VTCM. |
| Android | `minSdk 31`, `targetSdk 37`, `compileSdk 37`. The handoff notes report Android 16 on the test phone; confirm on your device. |
| Qualcomm QNN | `2.53.0` pinned, Hexagon V73 libraries including `libQnnHtpPrepare.so`. |
| LiteRT-LM | `0.21.0` Android AAR with patched `liblitertlm_jni.so`. |
| LiteRT NPU runtime | `2.5.0` Qualcomm compiler plugin + dispatch; the Maven plugin is patched at build time. |
| App | Package `com.google.aiedge.gallery`, `versionName 1.0.23`, `versionCode 60`, `arm64-v8a` only. |
| Model | `Gemma3-1B-IT_q8_srq_sm8635.litertlm`, 1,024,721,184 bytes, SHA-256 `16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`. |
| Firmware / SELinux | Not pinned or verified. Some firmware/SELinux policies may deny vendor DSP/sysfs access. |

> **Disclaimer for other devices and firmware.** This is an experimental fork built around one
> phone model and pinned binary offsets in QNN 2.53.0 and LiteRT NPU runtime 2.5.0. Using it on
> another SoC, device, Android version, or firmware is unsupported. In particular, precompiled
> SM8550 NPU contexts request 8 MB VTCM and fail on the 4 MB VTCM SM8635. No compatibility with
> other devices/firmware is claimed.

## What this fork adds

The upstream Gallery does not expose the Qualcomm Hexagon NPU on SM8635. This branch adds it
experimentally:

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

The SM8635 model has no embedded QNN contexts; it is JIT-compiled on the phone with **Compile NPU
model** from the navigation drawer. The model is distributed without a Hugging Face token. Its
SHA-256 is `16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`.

The fork also contains in-app diagnostics without `adb` (**Settings -> Save diagnostic logs**),
a persistent NPU compile cache (`files/npu_compile_cache_v2`), a foreground compile service with
a crash-safe journal and native crash markers, and SRQ/Q8 model tooling in `scripts/`. The full
stack details are in [`F6_NPU.md`](F6_NPU.md); the reasoning and verification record are in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

Key changes and their engineering decision records:

| Change | Where |
| --- | --- |
| Per-SoC allowlist model selection (SM8635 SRQ model, not the precompiled SM8550 model) | [D1](docs/DECISIONS.md#d1-sm8635-vtcm-mismatch) |
| SM8635 FP16 capability patch in `libf6npu_patch.so` | [D2](docs/DECISIONS.md#d2-sm8635-fp16-capability-patch) |
| Model distribution on GitHub Releases with size/SHA-256 verification (no HF token) | [D3](docs/DECISIONS.md#d3-model-distribution-and-checksum-verification) |
| LiteRT-LM JNI patch so the compiler plugin directory is set | [D4](docs/DECISIONS.md#d4-litert-lm-jni-compiler-library-directory) |
| Foreground compile service, journal, and crash diagnostics | [D5](docs/DECISIONS.md#d5-foreground-compile-diagnostics) |
| Dispatch options shim (status 6 to status 5) | [D6](docs/DECISIONS.md#d6-qualcomm-dispatch-run-options-shim) |
| Compiler plugin patch rejecting `DynamicUpdateSlice` and cache v2 | [D7](docs/DECISIONS.md#d7-gemma3-kv-cache-corruption-and-dynamicupdateslice) |
| **Compile NPU model** dialog in the navigation drawer | [D8](docs/DECISIONS.md#d8-beta10-compile-dialog) |
| QNN prepare failures for Qwen models / experimental source-built plugin | [D9](docs/DECISIONS.md#d9-qwen-model-compile-failures) |
| Primary path for issue #857: Gemma3-1B SRQ; Qwen3.5 SRQ experimental/secondary | [D10](docs/DECISIONS.md#d10-gemma3-1b-srq-is-the-primary-path-for-issue-857) |
| SM8635-only opt-in runtime NPU override for all LiteRT-LM `.litertlm` models (non-default, preserves order/visionAccelerator) | [D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models) |

## Quick start

### Install the beta

1. Download the latest beta APK from [Releases](https://github.com/TigranAko/gallery/releases) or
   from the `gallery-f6-npu` artifact of the latest successful
   [Build Android APK](https://github.com/TigranAko/gallery/actions/workflows/build_android.yaml)
   run on branch `f6-npu`. The latest published pre-release is beta.10 (CI run `51909230508`,
   commit `3c334521`, asset `app-release.apk`, SHA-256
   `933ebef00147fd9cc254133fbf452ce71a865c7aa9011b724e86a27dee5e8888`).
2. Allow installation from your browser or file manager.
3. Open the new **Edge Gallery** (package `com.google.aiedge.gallery`). It installs next to the
   official app (`com.google.ai.edge.gallery`).

Only `arm64-v8a` is packaged. Release builds are signed with the stable GitHub Actions signing key
when the `F6_KEYSTORE_BASE64` secret is available; if that secret is unavailable, CI falls back to
a debug signature and warns in the log. A debug-signed build may require uninstalling a previous
signed beta before installing a new one.

### Build

The workflow is public at
[`.github/workflows/build_android.yaml`](https://github.com/TigranAko/gallery/blob/f6-npu/.github/workflows/build_android.yaml)
on branch `f6-npu`:

```bash
gh workflow run build_android.yaml --ref f6-npu -R TigranAko/gallery
gh run download <run-id> -R TigranAko/gallery -n gallery-f6-npu
```

See [docs/TESTING.md](docs/TESTING.md) for what CI verifies without a device.

## Test it

1. Close other heavy apps and make sure plenty of RAM and storage are free. The compile dialog
   requires at least 1 GiB free storage (or twice the model size, whichever is larger) and at
   least 512 MiB available RAM before starting.
2. Open **Gemma3-1B-IT NPU** and download/import `Gemma3-1B-IT_q8_srq_sm8635.litertlm`
   (~977 MiB). The allowlist points SM8635 at the GitHub Release asset; no Hugging Face token is
   needed. Do not use the SM8550 precompiled `.litertlm` on SM8635.
3. Open **Compile NPU model** from the navigation drawer, select `Gemma3-1B-IT NPU`, and start
   compilation. The report in `Downloads/Gallery-F6-NPU/logs/gallery-f6-diagnostics-*-npu-compile*.txt` should show
   `compiler_plugins_applied=1`, 53 QNN contexts, 52 serialized context binaries (observed in the
   beta.9 report), and about 2 GB of cache files in `files/npu_compile_cache_v2`; `No compiler
   library dir set` or plugin failures are treated as failures. On subsequent starts the report
   should show a cache hit, as in the beta.10 report (6,422 ms, `cached_model_hit=true`).
   The same dialog also compiles Gemma-4-E2B-it on the Poco F6: beta.10 on-device reports show a
   first JIT compile in ~101 s (4 QNN contexts, 4 context binaries) and a cache hit in ~60 s,
   even though the model declares only GPU/CPU. This is compile/cache evidence only; on-device
   inference for Gemma-4-E2B-it is not yet verified, and the NPU cache is per-device and must be
   compiled locally.
4. In the model settings choose the **NPU** accelerator, start a chat, and test short and long
   prompts. Expected NPU chat report signals include `f6_patch=loaded+options_shim`, no
   `Failed to find Qualcomm options in LiteRtOptions`, and correct answers (not beta.8
   gibberish). On-device beta.9/beta.10 screenshots show correct short Russian answers on NPU;
   long prompts are not yet recorded. If initialization fails, use **Settings -> Save diagnostic
   logs** and inspect `Downloads/Gallery-F6-NPU/logs/gallery-f6-diagnostics-*.txt`.
5. Run the benchmark on NPU to obtain controlled numbers; **no controlled benchmark has been
   recorded yet**. Only observed UI latencies are documented in
   [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Full manual verification criteria are in
[docs/TESTING.md](docs/TESTING.md#on-device-verification-checklist). For failures, start with
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## What to expect and known limitations

- **Status is beta.** On-device beta.9/beta.10 Gemma3-1B SRQ compile and chat are recorded on the
  physical Poco F6, but a controlled benchmark, longer prompts, and broader device/firmware
  validation are still pending. The beta.9 Termux validation and the on-device reports both
  produced 53 QNN contexts; the beta.9 on-device report serialized 52 context binaries.
- **Only Poco F6 / SM8635 / Hexagon v73 is targeted.** Other devices and firmware are unsupported.
  Some firmware/SELinux policies may deny vendor DSP/sysfs paths. The app's diagnostic report
  contains only this app's own logcat, so kernel audit `avc: denied` messages are not captured;
  check them separately with `adb logcat` or kernel logs if needed. If the NPU runtime cannot load
  on such firmware, use the CPU backend.
- **Pinned native stack.** `libf6npu_patch.so` patches exact offsets in QNN `2.53.0`
  `libQnnHtpPrepare.so` and the Qualcomm dispatch `2.5.0` interface table. Do not update QNN or
  the NPU runtime without revalidating offsets and library hashes. QNN `2.53.0` marks SM8635 as
  non-FP16; without the helper, the offline validator rejects float/INT16 ops with `error=3110`
  and the plugin falls back to CPU.
- **Model support is narrow.** Current status recorded in the repo:

  | Model | NPU status | Notes |
  | --- | --- | --- |
  | `Gemma3-1B-IT_q8_srq_sm8635.litertlm` | On-device beta.9/beta.10 compile and chat observed; no controlled benchmark | 53 QNN contexts; beta.9 JIT compile 120.6 s (52 context binaries), beta.10 cache hit 6.4 s; observed short-prompt NPU UI latency 2.6-4.7 s. |
  | `Qwen3_1.7B.litertlm` | Fails QNN prepare on the Maven plugin | Beta.10 report: `q::QNN_RmsNorm`, `QnnGraph_finalize status 0x3ea`, 0 plugins applied. |
  | `Qwen3.5-4B_int8.litertlm` | Fails QNN prepare on the Maven plugin | Beta.10 report: `qnn_partition_1` failed on `q::flat_from_vtcm` (`0x3ea`); may not fit a 12 GB phone as an on-device JIT compile. |
  | `Qwen3.5-2B_int8.litertlm` | Reported as failing QNN prepare on the Maven plugin | The baseline README and handoff notes list it as failing; a specific per-op error code is not recorded in `F6_NPU.md`. |
  | `Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm` | Not for SM8635 | Precompiled contexts need 8 MB VTCM; SM8635 has 4 MB and fails with QNN context error `5005`. |
  | `gemma-4-E2B-it.litertlm` (2,588,147,712 bytes) | Compile/cache observed on beta.10; on-device inference not verified | Declares `accelerators=GPU/CPU`, `supports_npu=false`; AI Chat settings offer GPU/CPU only, but **Compile NPU model** allows compiling it. First JIT compile 100,995 ms (~101 s; 4 QNN contexts, 4 context binaries), cache hit 59,747 ms (~60 s), 5 cache files / 3,398,738,448 bytes (3,242 MB). Compile/cache timings only, not a benchmark. See [D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models). |

- **Gemma3-1B SRQ is the primary path.** Qwen3.5 SRQ work is experimental and secondary, is not
  required for issue #857, and is not verified on device. Qwen3.5 SRQ NPU experiments have an
  unresolved CDSP subsystem restart (SSR) / error 1003. Use the Gemma3-1B SRQ path for primary
  validation.
- **Experimental source-built plugin is not in the APK.** `build_qnn_plugin.yaml` and the
  matching scripts build an experimental plugin from LiteRT `v2.5.0` with many additional
  patches. That artifact is not integrated into the release APK workflow and has no verified
  on-device result.
- **Compile is memory- and IO-heavy.** Close other heavy apps and do not run concurrent QNN
  compiles. A 1B compile can use several GB of RAM/IOVA and take minutes; the app runs it in a
  foreground service and writes a crash-safe journal. If a compile process dies, the next launch
  automatically saves a `npu-compile-aborted` report with the journal and native crash marker to
  `Downloads/Gallery-F6-NPU/logs`. A 4B model may not fit a 12 GB phone.
- **Local Downloads layout (outside git).** On-device diagnostic reports are saved by the app
  under `Downloads/Gallery-F6-NPU/logs/` (physical path
  `/storage/emulated/0/Download/Gallery-F6-NPU/logs/`). Downloaded APKs, CI artifacts, and
  release builds are kept in `Downloads/Gallery-F6-NPU/releases/`.
- **Observed latency only, no controlled benchmark.** See
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the recorded short-prompt UI timings and compile
  reports. There is no controlled benchmark, token/s, thermal, or long-prompt dataset.
- **Licenses.** The model and QNN runtime remain subject to their own licenses/terms.

## Documentation

| Document | Contents |
| --- | --- |
| [`F6_NPU.md`](F6_NPU.md) | Deep technical description of the native stack, patches, compatibility notes, and full version history. |
| [`docs/DEVICE_NOTES.md`](docs/DEVICE_NOTES.md) | Device/hardware requirements, pinned runtime/library hashes, model and allowlist details, firmware notes. |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Engineering decision log: Problem -> Consequence -> Cause -> Fix -> Verification -> Conclusion, with an index table. |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Symptom/error text -> cause -> how to check -> what to do. |
| [`docs/TESTING.md`](docs/TESTING.md) | What CI checks without a device, what must be verified manually, and the on-device checklist. |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Observed beta.9/beta.10 on-device UI latencies, Gemma3-1B compile reports, and Gemma-4-E2B-it compile/cache reports, with explicit non-benchmark limitations. |
| [`HANDOFF.md`](HANDOFF.md) | Current technical handoff: Gemma3-1B primary path and experimental Qwen investigation notes. |
| [`docs/release-notes/v1.0.23-f6-npu-beta.1.md`](docs/release-notes/v1.0.23-f6-npu-beta.1.md), [`docs/release-notes/v1.0.23-f6-npu-beta.2.md`](docs/release-notes/v1.0.23-f6-npu-beta.2.md) | Early beta release notes; later beta history is recorded in [`F6_NPU.md`](F6_NPU.md#status). |

## Upstream and license

The `main` branch is an unmodified mirror of upstream. This fork's code is distributed under the
Apache License 2.0, like the upstream project. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The APK also contains third-party components: LiteRT/LiteRT-LM (Apache 2.0), Qualcomm QNN runtime
libraries (Qualcomm terms), and optionally downloaded Gemma model weights (Gemma Terms of Use).
