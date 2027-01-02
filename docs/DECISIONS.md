# Engineering decisions

This log records the engineering decisions made while bringing the Hexagon v73 NPU up on the
Poco F6 (SM8635). Each entry follows the same structure: **Problem -> Consequence -> Cause -> Fix ->
Verification -> Conclusion**. Facts are taken from this repository's code, workflows, scripts,
release notes, and git history. Items that still require on-device verification are marked.

Related documents: [README](../README.md) | [BENCHMARKS](BENCHMARKS.md) |
[DEVICE_NOTES](DEVICE_NOTES.md) | [TROUBLESHOOTING](TROUBLESHOOTING.md) |
[TESTING](TESTING.md) | [F6_NPU.md](../F6_NPU.md)

## Index

| Symptom | Short answer | Decision |
| --- | --- | --- |
| Precompiled SM8550 model fails on Poco F6 with QNN error `5005` | SM8550 contexts need 8 MB VTCM; SM8635 has 4 MB. Use the per-SoC SRQ model and compile on device. | [D1](#d1-sm8635-vtcm-mismatch) |
| QNN prepare rejects float/INT16 ops with `error=3110` / `The SocModel doesn't support FP16` | QNN 2.53 marks SM8635 non-FP16; flip the `SocInfo` capability byte with `libf6npu_patch.so`. | [D2](#d2-sm8635-fp16-capability-patch) |
| Model download needs a Hugging Face token or is hard to verify | Host the model on GitHub Releases and pin size/SHA-256 in the allowlist and assembly workflow. | [D3](#d3-model-distribution-and-checksum-verification) |
| `No compiler library dir set`, model silently runs on CPU | LiteRT-LM 0.21.0 JNI never sets the compiler-plugin directory; NOP the branch at `0x5eb414`. | [D4](#d4-litert-lm-jni-compiler-library-directory) |
| Compile process dies near serialization without a clear report | Compile in a foreground service with a crash-safe journal and native crash markers. | [D5](#d5-foreground-compile-diagnostics) |
| `Failed to find Qualcomm options in LiteRtOptions`, `DELEGATE` invoke fails | Shim dispatch options to map status 6 (`NotFound`) to 5 (`Unsupported`). | [D6](#d6-qualcomm-dispatch-run-options-shim) |
| NPU chat answers are incoherent; decode fills all KV positions | Patch the plugin to reject Gemma2-only `DynamicUpdateSlice` lowering and move cache to v2. | [D7](#d7-gemma3-kv-cache-corruption-and-dynamicupdateslice) |
| Where is NPU compilation in the UI? | Since beta.10 it is the **Compile NPU model** dialog in the navigation drawer. | [D8](#d8-beta10-compile-dialog) |
| Qwen models fail in QNN prepare on the Maven plugin | Known limitation of the current APK plugin; a source-built plugin workflow exists but is not integrated. | [D9](#d9-qwen-model-compile-failures) |
| What is the main path for SM8635/Poco F6 NPU support (upstream issue #857)? | Gemma3-1B SRQ is the primary path; beta.9/beta.10 compile and chat observed on one Poco F6; no controlled benchmark yet; Qwen3.5 SRQ is experimental/secondary and unverified. | [D10](#d10-gemma3-1b-srq-is-the-primary-path-for-issue-857) |
| A LiteRT-LM `.litertlm` model declares only GPU/CPU (`supports_npu=false`), how can it offer NPU? | On SM8635 only, add NPU as an extra opt-in accelerator appended to the declared list; keep NPU non-default and preserve order/visionAccelerator. | [D11](#d11-sm8635-runtime-npu-override-for-litert-lm-models) |
| Diagnostic reports and release APKs clutter the Downloads root | Save reports under `Downloads/Gallery-F6-NPU/logs/` and keep APKs/artifacts under `Downloads/Gallery-F6-NPU/releases/`. | [D12](#d12-diagnostics-and-release-downloads-layout) |
| Opening OK in Gemma-4 settings crashes with `Key Visual token budget is missing in the map` | Populate config dialog values for configs added asynchronously; never use `getValue` for a key that can be absent. | [D13](#d13-config-dialog-missing-key-crash-for-dynamically-added-configs) |

## D1 SM8635 VTCM mismatch

**Problem.** Beta.4's allowlist pointed `sm8635` at the SM8550 precompiled model
`Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm`. On the Poco F6, both NPU chat and compile failed with:

```text
Request feature vtcm size with value 8388608 unsupported
Failed to create context from binary with err 0x138d
Failed to create QNN context: 5005
```

**Consequence.** NPU chat and compilation were impossible on SM8635 even though the app accepted
the device for `qualcomm_hexagon_v73`.

**Cause.** SM8550 and SM8635 are both Hexagon v73, but SM8635 has 4 MB VTCM while the precompiled
SM8550 contexts request 8 MB. The model artifact was selected only by the device-requirement
group, not by SoC-specific model files.

**Fix.** Add `socToModelFiles` mappings in `model_allowlists/1_0_23.json`:
- `sm8635` -> `Gemma3-1B-IT_q8_srq_sm8635.litertlm` (1,024,721,184 bytes) from GitHub Release
  `f6-npu-models-v1`, JIT-compiled on device with **Compile NPU model**.
- `sm8550` keeps the precompiled ModelScope model.
- `sm8635` added to the `qualcomm_hexagon_v73` device-requirement group.

**Verification.** `F6NpuAllowlistTest` parses the real `model_allowlists/1_0_23.json` and asserts
the SM8635 file name, size, URL, and that it is not the SM8550 artifact; it also checks that
`qualcomm_hexagon_v73` accepts SM8635/SM8550 and rejects an unrelated Tensor device. Beta.5's
GitHub Actions run `51376925850` (commit `924b0780`) passed allowlist, APK verification, and
signing checks. On-device beta.9/beta.10 Gemma3-1B SRQ compile and short-prompt chat are recorded
in reports/screenshots outside git (see D7/D10 and [BENCHMARKS](BENCHMARKS.md)); a controlled
benchmark remains pending. See [DEVICE_NOTES](DEVICE_NOTES.md#models-and-allowlist).

**Conclusion.** Keep per-SoC model selection. Do not load SM8550 precompiled NPU contexts on
SM8635.

## D2 SM8635 FP16 capability patch

**Problem.** After selecting the SM8635 SRQ model, QNN 2.53's offline op validator rejected
float/INT16 ops with `The SocModel doesn't support FP16` (`error=3110`) and the compiler plugin
fell back to CPU.

**Consequence.** On-device NPU JIT compilation could not produce valid QNN contexts.

**Cause.** QNN `2.53.0` marks SM8635 as not supporting FP16 in its `SocInfo` table in
`libQnnHtpPrepare.so`, even though the hardware supports FP16.

**Fix.** Add `libf6npu_patch.so` (source `Android/src/app/src/main/cpp/f6_npu_patch.c`, built with
`scripts/build_f6_npu_patch.sh`). Before any NPU `Engine` is created (compile, chat, or
benchmark), `F6NpuPatch.ensureLoaded()` loads it on SM8635/API >= 31. The helper finds the loaded
`libQnnHtpPrepare.so` and flips the SM8635 `SocInfo` FP16 capability byte at `+0x2d` from `0` to
`1`. It is a no-op on other SoCs. The QNN library remains pinned to `2.53.0` and its exact hash is
checked in the APK.

**Verification.** Termux validation with LiteRT-LM 0.21.0 + compiler plugin 2.5.0 + dispatch
2.5.0 + QNN 2.53.0 on Gemma3-270M SRQ compiled and executed `prefill_128` and `decode` QNN
contexts on the NPU after the patch; without it the validator rejected ops with `error=3110`.
`scripts/verify_f6_apk.py` checks the helper's size/hash and patch markers (`SM8635`,
`libf6npu_patch.so`, and the dispatch-shim marker). Beta.5 CI run `51376925850` (commit
`924b0780`) passed those checks. Final Gemma3-1B SRQ on-device beta.9/beta.10 compile and
short-prompt chat are recorded in D7/D10 and [BENCHMARKS](BENCHMARKS.md); a controlled benchmark
remains pending.

**Conclusion.** Keep the helper loaded before engine creation and keep QNN pinned to `2.53.0`
until offsets and hashes are revalidated.

## D3 Model distribution and checksum verification

**Problem.** The SM8635 model is large (~1 GiB), must be distributed without requiring a Hugging
Face token, and must be verifiably the exact JIT-compatible SRQ model rather than the incompatible
SM8550 precompiled file.

**Consequence.** Without pinned distribution, users could download the wrong artifact or be
blocked by authentication, and a corrupted or swapped model would only fail on device.

**Cause.** Upstream's precompiled SM8550 model is not usable on SM8635; the fork's SM8635 model
needed a public, stable download path and integrity checks.

**Fix.**
- Publish `Gemma3-1B-IT_q8_srq_sm8635.litertlm` as an asset of the GitHub Release
  [`f6-npu-models-v1`](https://github.com/TigranAko/gallery/releases/tag/f6-npu-models-v1).
- `.github/workflows/assemble_f6_model.yaml` concatenates `part-*` assets, verifies the exact
  expected size (`1024721184`) and SHA-256
  (`16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`), uploads the final asset,
  and deletes the parts.
- The allowlist points `sm8635` at that release asset with `sizeInBytes = 1024721184`; no Hugging
  Face token is needed.
- The Q8/SRQ pipeline scripts (`pack_f6_q8_model.py`, `prune_q8_sigs.py`, `q8_calibrate.py`,
  `q8_srq_quantize.py`, `fix_signature_io.py`, `make_kv_io_int16.py`, `optimize_srq_embed.py`,
  `swap_dus_pairs.py`, `fast_tflite.py`) live in `scripts/`.

**Verification.** The assembly workflow asserts both size and SHA-256 before upload; the release
tag and asset exist. `F6NpuAllowlistTest` asserts the SM8635 URL and size in the allowlist. The
helper patches in the APK are separate and verified by `verify_f6_apk.py`.

**Conclusion.** Keep the model on the release asset with pinned size/SHA-256. Do not switch the
SM8635 allowlist entry to an unverified or precompiled SM8550 artifact.

## D4 LiteRT-LM JNI compiler library directory

**Problem.** Beta.6 diagnostics showed LiteRT logging `No compiler library dir set`; the engine
initialized successfully but the model ran on the CPU instead of being compiled for the NPU.

**Consequence.** Users saw a successful compile with no QNN contexts, and NPU chat silently used
the CPU. The compiler plugin was never loaded.

**Cause.** LiteRT-LM `0.21.0`'s Android JNI `nativeCreateEngine` passes `nativeLibraryDir` to
`SetLitertDispatchLibDir(...)` but never calls `SetLitertCompilerLibDir(...)`. The conditional
branch at `0x5eb414` (`HasNvidiaDispatchLibrary`) prevents the existing fallback from reusing the
native library directory as the compiler-plugin directory.

**Fix.**
- `scripts/patch_f6_litertlm_jni.py` verifies the official `litertlm-android-0.21.0.aar` SHA-256
  and the original instruction, replaces the branch at `0x5eb414` with `NOP`, verifies the
  patched `liblitertlm_jni.so` hash, and installs the patched AAR into a local Maven repository
  used by the CI build.
- `NpuModelCompiler` parses the app's own logcat during compilation (signals include
  `no_compiler_library_dir_set`, `compiler_plugins_applied`, QNN context count, serialized
  context bins, and cache hits). A compile that logs `No compiler library dir set` or applies 0
  plugins without QNN contexts/cache hit is reported as a failure instead of a false success.

**Verification.** On-device beta.6 diagnostics confirmed the patched JNI loads the compiler
plugin and compiles 27 subgraphs before the process died near the end of serialization (fixed in
D5/D6/D7 history). CI run `51520213990` (commit `c47402e9`) passed; `verify_f6_apk.py` checks the
patched JNI size/hash, the presence of the expected JNI string, and the NOP instruction at
`0x5eb414`. Gemma3-1B SRQ on-device beta.9/beta.10 compile and short-prompt chat are recorded
in D7/D10 and [BENCHMARKS](BENCHMARKS.md); a controlled benchmark remains pending.

**Conclusion.** Keep the JNI patch and the log-based compile failure detection. Revalidate the
offset and hashes before changing LiteRT-LM.

## D5 Foreground compile diagnostics

**Problem.** Beta.6's on-device compile compiled 27 subgraphs and serialized context binaries but
the app process died near the end of serialization before writing the cache file. The report
stopped after `QnnContext_getBinary done ... context = 0x1a` with no crash marker.

**Consequence.** The compile produced no usable cache and there was little evidence to distinguish
background freezing/LMK from a native abort.

**Cause.** The multi-minute native compile ran without foreground priority; a background process
can be frozen or killed by LMK, and an in-process logcat writer dies with a native crash.

**Fix.** Beta.7 added:
- `NpuCompileService`, a `dataSync` foreground service with a partial wake lock so the compile
  process stays foreground and unfrozen while the screen may be off.
- A crash-safe compile journal (`cache/diagnostics/npu-compile-timeline.txt`) synced on every
  line, with start, stage, heartbeat, outcome, and finished events.
- Async-signal-safe crash handlers in `libf6npu_patch.so` for `SIGABRT/SIGSEGV/SIGBUS/SIGILL/
  SIGFPE` writing `native-crash.txt`.
- On next launch, `NpuDiagnostics` archives the previous session and automatically saves a
  `npu-compile-aborted` report if the journal has no `event=finished`.

**Verification.** On-device beta.7 verification (report
`gallery-f6-diagnostics-20261224-165748-npu-compile.txt`) shows a successful JIT compile with
`compiler_plugins_applied=1`, `qnn_contexts_created=27`, `serialized_context_bins=27`,
`jit_model_reserialized=true`, and no native crash marker. CI run `51595937209` passed the
allowlist, APK verification, and signing checks. NPU chat then failed on invoke, which led to D6.

**Conclusion.** Keep compilation in the foreground service with the journal and crash markers.
Users should still close other heavy apps and avoid concurrent compiles.

## D6 Qualcomm dispatch run options shim

**Problem.** After beta.7's successful NPU compile and context load, NPU chat failed on invoke:

```text
Failed to find Qualcomm options in LiteRtOptions
Failed to set dispatch invocation options: 6
Node number 79 (DELEGATE) failed to invoke
```

**Consequence.** Compiled QNN contexts could not be used for inference even though compilation
succeeded.

**Cause.** LiteRT-LM `0.21.0` supplies per-run `LiteRtOptions` to the compiled model without a
Qualcomm options payload. Qualcomm dispatch `2.5.0` rejects those options with
`kLiteRtStatusErrorNotFound` (6). LiteRT's dispatch delegate is designed to keep compile-time
options when the backend reports `kLiteRtStatusErrorUnsupported` (5).

**Fix.** Beta.8 extended `libf6npu_patch.so` to install a shim in the loaded Qualcomm dispatch
`LiteRtDispatchInterface_V1` table before LiteRT initializes dispatch. It replaces the
`invocation_context_set_options` entry (25th entry point) with a shim that calls the real function
and maps status `6` to `5`, retrying nothing. `F6NpuPatch.status()` reports
`loaded+options_shim` when both the FP16 and dispatch patches are installed.

**Verification.** On-device beta.8 diagnostics (`gallery-f6-diagnostics-20261225-*-npu-compile.txt`)
show `f6_patch=loaded+options_shim` and NPU chat running without the Qualcomm options error;
compile produced 27 QNN contexts. CI run `51601897921` (commit `6b2bd8ed`) passed; `verify_f6_apk.py`
checks the helper's dispatch-shim markers and exported installer symbol, and checks the library
hash. After this fix, chat output was still incoherent due to D7; the D7 fix was then observed
with correct short-prompt answers on device in beta.9/beta.10 (see D7 and
[BENCHMARKS](BENCHMARKS.md); no controlled benchmark yet).

**Conclusion.** Keep the status shim for dispatch `2.5.0` + LiteRT-LM `0.21.0`. Confirm
`f6_patch=loaded+options_shim` in diagnostics when debugging NPU invoke failures.

## D7 Gemma3 KV cache corruption and DynamicUpdateSlice

**Problem.** Beta.8 NPU chat produced incoherent answers (for example,
`The capital of course to answer is the capital of France has a...`) even after the options
error was removed. Comparing CPU and NPU decode caches showed all 26 K/V caches were filled across
all 1280 positions on NPU instead of only position 0; prefill also failed QNN validation with
`error 3110`.

**Consequence.** NPU chat answered incorrectly on Gemma3 despite valid QNN contexts, and the
broken compiled decode graph was cached for reuse.

**Cause.** LiteRT NPU runtime `2.5.0`'s `BuildDynamicUpdateSliceOp` implements a Gemma2-only
lowering assuming the KV time axis is dimension 1. Gemma3 uses dimension 2 for K
(`[1, 1, 1280, 256]`) and dimension 3 for V (`[1, 1, 256, 1280]`), so the lowering overwrote the
KV cache with the last token across all positions.

**Fix.**
- `scripts/patch_f6_qnn_plugin.py` patches `libLiteRtCompilerPlugin_Qualcomm.so` at offset
  `0x5d610`: `b.ne 0x5d724` becomes `b 0x5d724`. This makes `DynamicUpdateSlice` always take the
  error path and stay on the correct TFLite CPU kernel for any model layout. The script verifies
  the input plugin SHA-256, original instruction, and patched plugin SHA-256.
- Beta.9 moves the persistent compile cache to `files/npu_compile_cache_v2` and deletes the
  legacy `files/npu_compile_cache` directory on first launch so the broken beta.8 cache is not
  reused.
- Compile diagnostics additionally parse failed ops (`could not create op`,
  `No constructible op`) and non-zero `QnnGraph_finalize done. status`.

**Verification.**
- Termux with the patched plugin compiled `gemma3-1b-q8-srq-full-opt.litertlm` into 53 QNN
  contexts (2,010,186,176-byte cache), answered plain/one-word/number-list prompts correctly,
  and direct decode updated only position 0 (253/256 non-zero KV elements), with argmax matching
  CPU.
- CI run `51899827519` (commit `6f38ca61`) passed; `verify_f6_apk.py` checks the patched plugin
  size/hash and the patched instruction bytes at `0x5d610`.
- On-device beta.9 report `gallery-f6-diagnostics-20261226-083923-npu-compile.txt` shows a
  successful Gemma3-1B SRQ JIT compile in 120,607 ms (`elapsed_engine_ms=119,459`) with
  `f6_patch=loaded+options_shim`, `compiler_plugins_applied=1`, 53 QNN contexts, 52 serialized
  context binaries, and a 2,010,186,176-byte cache (1 file, 1,918 MB); no failed ops or
  finalize failure.
- On-device beta.10 report `gallery-f6-diagnostics-20261227-182811-npu-compile.txt` shows a
  cache hit in 6,422 ms (`elapsed_engine_ms=4,795`), `cached_model_hit=true`, 53 QNN contexts,
  and `f6_patch=loaded+options_shim`.
- Local screenshot `screenshot_2.jpg` (2026-12-26 08:42:29, beta.9) shows correct Russian
  answers on NPU at observed UI timings 3.3 s and 2.6 s vs 1.4 min CPU; `screenshot_1.jpg`
  (2026-12-27 18:30:51, beta.10) shows a correct fluent Russian greeting on NPU at 4.7 s vs
  1.5 min CPU. These are single-device observed UI timings, not a controlled benchmark; see
  [BENCHMARKS](BENCHMARKS.md). Longer prompts and other firmware/devices remain unverified.

**Conclusion.** Keep `DynamicUpdateSlice` on the CPU kernel via the plugin patch for all models.
Bump/rename the persistent cache whenever plugin behavior changes.

## D8 Beta10 compile dialog

**Problem.** NPU compilation lived inside the **Settings** dialog as a subsection. It was not a
top-level action, and its status/progress was only visible while the Settings dialog stayed open.

**Consequence.** Compilation was hard to discover and manage alongside downloaded/imported
`.litertlm` models.

**Cause.** NPU compilation was originally added as a settings subsection in beta.4.

**Fix.** Commit `3c334521` introduced beta.10:
- Removed `NpuCompileSection` from `SettingsDialog.kt`.
- Added a **Compile NPU model** dialog opened from the navigation drawer in `HomeScreen.kt`.
- The dialog lists downloaded/imported `.litertlm` models, shows SoC/runtime versions,
  elapsed time, live progress, cache size, and the saved report path.
- The compile job runs in an app-level coroutine (`NpuModelCompiler`) and in the foreground
  service, so closing the dialog does not abort a running compile.

**Verification.** Code is present in
`Android/src/app/src/main/java/com/google/ai/edge/gallery/ui/home/NpuCompileSection.kt` and
`HomeScreen.kt`. GitHub Actions run `51909230508` (commit `3c334521`) passed allowlist, APK
verification, and signing checks. Beta.10 is published as pre-release
`v1.0.23-f6-npu-beta.10` with asset `app-release.apk`, SHA-256
`933ebef00147fd9cc254133fbf452ce71a865c7aa9011b724e86a27dee5e8888` (matching the CI artifact);
beta.9 remains an earlier pre-release. The allowlist description string still mentions the old
Settings path; the UI itself is the drawer dialog. On-device beta.10 Gemma3-1B SRQ cache-hit
compile (`20261227-182811-npu-compile`, 6,422 ms, 53 QNN contexts) and short-prompt NPU chat are
recorded in D7/D10 and [BENCHMARKS](BENCHMARKS.md); a controlled benchmark remains pending.
Qwen compile attempts are covered in D9.

**Conclusion.** Use **Compile NPU model** in the navigation drawer as the compile entry point.

## D9 Qwen model compile failures

**Problem.** On-device beta.10 compile attempts with other `.litertlm` models failed on the
Maven compiler plugin:
- `Qwen3_1.7B.litertlm`: failed after ~20 s on `q::QNN_RmsNorm`,
  `QnnGraph_finalize status 0x3ea`, `0 compiler plugins were applied successfully`, falling back
  to CPU/GPU (report `20261227-183144-npu-compile-failed`).
- `Qwen3.5-4B_int8.litertlm`: `qnn_partition_0` finalized `0x0`, `qnn_partition_1` failed on
  `q::flat_from_vtcm` (`0x3ea`) and fell back to CPU (report
  `20261227-183641-npu-compile-aborted`).
- The baseline `9635dd39` README listed `Qwen3.5-2B/4B` as still failing in QNN prepare on the
  Maven plugin; `F6_NPU.md` records concrete beta.10 failures only for Qwen3-1.7B and Qwen3.5-4B.
  `HANDOFF.md` notes a Qwen3.5-2B graph with 25,703 ops in SG0 and many concat/FC ops, but a
  specific per-op error code for the 2B model is not recorded in `F6_NPU.md`.
- Qwen3.5 SRQ experiments on the NPU are experimental and secondary, are not verified on device,
  and have an unresolved CDSP subsystem restart (SSR) / error 1003. They are not the primary path
  for issue #857; see [D10](#d10-gemma3-1b-srq-is-the-primary-path-for-issue-857).

**Consequence.** Gemma3-1B SRQ is the only model with a documented NPU validation path and is the
primary path for issue #857; Qwen models are not usable on the NPU with the current APK plugin
and should not be expected to work.

**Cause (as recorded in the repo).** The Maven 2.5.0 plugin lacks or incorrectly lowers several
op patterns needed by the Qwen graphs on V73 (recorded failures include `QNN_RmsNorm` and
`flat_from_vtcm` after TCM migration). The handoff notes also list V73 limits: partitioning/memory
pressure, VTCM tiling limits (8 MB requirement vs 4 MB VTCM), and INT16 FC issues on large output
channels.

**Fix (current state: experimental, not integrated).** The branch contains:
- `.github/workflows/build_qnn_plugin.yaml`, a manual (`workflow_dispatch`) workflow that
  checks out LiteRT `v2.5.0`, applies scripts in `scripts/` (`dynamic_update_slice_op_builder.cc`,
  `cumsum_op_builder.cc`, `fully_connected_op_builder.cc`, `patch_select_op_builder.py`,
  `patch_f32_elementwise.py`, `patch_partial_npu.py`, `patch_shared_weight_names.py`,
  `patch_transpose_concat.py`, plus RMSNorm-marker/IR-guard edits), builds
  `libLiteRtCompilerPlugin_Qualcomm.so` and a matching source-built `libLiteRt.so`, and uploads
  them as the `qnn-compiler-plugin` artifact.
- Experimental switches in `patch_partial_npu.py` (weight-budget partitioning, context
  serialization/freeing, JIT/weight-sharing/eviction options, default 384 MiB partition budget,
  optional `F6_NPU_*` environment switches).
- No integration into `.github/workflows/build_android.yaml`; the APK workflow still downloads
  the Maven AAR, patches the plugin DUS instruction, and `verify_f6_apk.py` pins the Maven plugin
  hash. The source-built plugin needs its paired source-built `libLiteRt.so` (ABI dependency),
  which is not packaged by the APK workflow.

**Verification.** The beta.10 failure reports are recorded in `F6_NPU.md`. The source-built
workflow exists in the branch and its script checks (`grep` assertions, build, strip, upload) are
documented there, but no successful on-device Qwen compile/chat result is recorded. `HANDOFF.md`
records Termux investigation notes and blockers (including VTCM/TCM limits and allocation issues)
that still require verification. Qwen support is therefore **unverified and incomplete**.

**Conclusion.** Keep the Maven plugin + DUS patch as the release path and Gemma3-1B SRQ as the
primary path for issue #857. Treat the source-built plugin and Qwen support (including Qwen3.5
SRQ) as experimental, secondary research until integrated, tested on device, and verified by
automated APK checks.

## D10 Gemma3-1B SRQ is the primary path for issue #857

**Problem.** Upstream
[google-ai-edge/gallery issue #857](https://github.com/google-ai-edge/gallery/issues/857)
requests NPU support for SM8635 / Poco F6. The repository also contains experimental
investigation of Qwen `.litertlm` models, including Qwen3.5 SRQ experiments, which can make the
acceptance path look broader or more ambiguous than it is.

**Consequence.** Without an explicit priority, Qwen3.5 research can block or distract from the
documented Gemma3-1B path, and readers may mistake experimental Qwen3.5 SRQ work for supported
on-device functionality.

**Cause.** Older handoff notes were framed around a Qwen3.5-4B investigation goal, while the
shipped allowlist model and the validated D1-D8 stack target Gemma3-1B SRQ. Qwen3.5 SRQ NPU
experiments also have an unresolved CDSP subsystem restart (SSR) / error 1003 and remain
unverified on device.

**Fix (documentation).** Make Gemma3-1B SRQ the primary path for issue #857 across README,
`F6_NPU.md`, `HANDOFF.md`, `DEVICE_NOTES.md`, `TESTING.md`, `TROUBLESHOOTING.md`, and this
decision log. Keep Qwen3.5 SRQ work explicitly experimental and secondary. This priority update
does not change app code, the allowlist, or build workflows.

**Verification.** Confirmed repository facts:
- `model_allowlists/1_0_23.json` maps `sm8635` to
  `Gemma3-1B-IT_q8_srq_sm8635.litertlm`; the model assembly workflow pins its size and SHA-256.
- D1-D8 document the Gemma3-1B SM8635 path; beta.9 Termux validation produced 53 QNN contexts,
  and on-device beta.9/beta.10 reports/screenshots show JIT compile/cache hit (53 QNN contexts),
  correct short-prompt Russian answers on NPU, and observed UI latencies of 2.6-4.7 s vs
  1.4-1.5 min CPU (single device, not a controlled benchmark; see [BENCHMARKS](BENCHMARKS.md)).
  A controlled benchmark, longer prompts, and other devices/firmware remain pending.
- Recorded beta.10 Qwen compile failures and the experimental source-built plugin remain
  unverified on device; Qwen3.5 SRQ NPU experiments have the unresolved CDSP SSR/err 1003 and no
  verified on-device result.
- Older Qwen3_1.7B local screenshots (December 23/24) are historical observations only and are
  not evidence for current on-device or benchmark results. The beta.9/beta.10 Gemma3 screenshots
  are local evidence outside git for the observed UI timings above.

**Conclusion.** Treat Gemma3-1B SRQ as the primary candidate path for closing issue #857. Do not
make beta.9/beta.10 verification or release decisions depend on Qwen3.5 SRQ. Keep Qwen support
experimental and secondary until it is integrated, verified on device, and covered by automated
APK checks.

## D11 SM8635 runtime NPU override for LiteRT-LM models

**Problem.** LiteRT-LM `.litertlm` models such as `Gemma-4-E2B-it` declare
`accelerators=GPU/CPU` and `supports_npu=false` in the allowlist. In the beta.10 app, AI Chat
settings for Gemma-4-E2B-it offer only GPU and CPU, yet **Compile NPU model** allows compiling the
same model on the Poco F6. The current fork beta.10 allowlist
(`model_allowlists/1_0_23.json`) includes Gemma-4-E2B-it with `accelerators: gpu,cpu`, and the app
fetches the allowlist from the fork's `f6-npu` branch; the Hugging Face model file is public.

**Consequence.** Model metadata that only declares GPU/CPU can hide the SM8635 NPU as an opt-in
accelerator even when the patched stack can compile the model for the NPU. The compile dialog and
AI Chat settings can also disagree about whether NPU is available.

**Cause.** The allowlist describes upstream accelerator declarations, not what this fork's
SM8635 native stack can compile. The compile dialog lists downloaded/imported `.litertlm` models
independently of the declared accelerator list, while chat settings follow the declared list.

**Fix (fork decision).** On SM8635 only, the fork adds NPU as an extra, opt-in accelerator for all
LiteRT-LM `.litertlm` models (both allowlist models and imported models):
- Append NPU at the end of the accelerator list so the existing order/default accelerator and
  `visionAccelerator` are preserved.
- Never make NPU the default through this override; models already declaring NPU keep their
  declared order.
- In the **Compile NPU model** dialog, label models made eligible by this F6 override as
  `NPU allowed (F6 override)` rather than `NPU not declared`.
- Leave other SoCs unchanged; they are out of scope.
- The override is applied at runtime rather than by editing `model_allowlists/1_0_23.json`. The
  NPU cache is per-device and is not shipped in the APK; users must compile locally via
  **Compile NPU model**.

**Verification (compile/cache only so far).** The supporting on-device observations are two beta.10
reports for
Gemma-4-E2B-it (Poco F6, SM8635, `f6_patch=loaded+options_shim`, LiteRT-LM 0.21.0, LiteRT NPU
2.5.0, QNN 2.53.0, `max_tokens=4000`, model path under
`Android/data/.../Gemma_4_E2B_it/6e5c4f1e395deb959c494953478fa5cec4b8008f/gemma-4-E2B-it.litertlm`,
`target_size_bytes=2588147712`):
- First JIT compile report
  `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162135-npu-compile.txt`:
  `elapsed_ms=100995` (~101 s), `elapsed_engine_ms=100163`, `success=true`, 1 compiler plugin,
  4 QNN contexts, 4 context binaries; cache 5 files total, 3,242 MB total (4 new files, 1,325 MB),
  `cache_bytes=3398738448`, `cache_files_total=5`, `new_cache_files=4`.
- Cache hit report
  `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162455-npu-compile.txt`:
  `elapsed_ms=59747` (~60 s), `elapsed_engine_ms=58901`, `success=true`, `new_cache_files=0`,
  `cache_files_total=5`; message: LiteRT loaded the compiled model without recompiling.
- The aborted report
  `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162255-npu-compile-aborted.txt`
  is not a successful measurement and is not counted.
- The reports show the model declares `accelerators=GPU/CPU supports_npu=false`, so AI Chat
  settings offered only GPU/CPU while **Compile NPU model** still compiled it.
- These are observed compile/cache timings only, not token throughput or generation benchmarks.
  Behavior is verified only as compile/cache so far and is experimental; on-device inference for
  Gemma-4-E2B-it is not yet verified.

**Conclusion.** Adopt the SM8635-only opt-in runtime NPU override under the constraints above:
append NPU without changing the default or `visionAccelerator`, keep models that declare NPU in
their existing order, and show `NPU allowed (F6 override)` in the compile dialog for models made
eligible by the override. Treat Gemma-4-E2B-it and other override-only models as experimental
compile/cache results until on-device inference is verified; keep the validated Gemma3-1B SRQ path
as the primary NPU path.

## D12 Diagnostics and release downloads layout

**Problem.** Diagnostic reports, CI artifacts, and downloaded APKs accumulated directly in the
public `Downloads` root alongside unrelated user files, making reports and release builds harder
to find and archive.

**Consequence.** Evidence and APKs were mixed with user downloads and paths differed between the
app output and local organization.

**Cause.** `NpuDiagnostics` wrote reports with MediaStore `RELATIVE_PATH` set to
`Environment.DIRECTORY_DOWNLOADS`, and release/CI APKs were copied into the `Downloads` root.

**Fix.** Write app diagnostic reports to the `Gallery-F6-NPU/logs` subdirectory under public
`Downloads` (physical path `/storage/emulated/0/Download/Gallery-F6-NPU/logs/`). `NpuDiagnostics`
returns the saved path relative to Downloads and the Settings/chat/compile UI messages show the
full relative path. Existing diagnostic logs and release/CI APKs on the test phone were moved out
of git into `Downloads/Gallery-F6-NPU/logs/` and `Downloads/Gallery-F6-NPU/releases/`
respectively. Keep future release downloads and CI artifacts in the `releases/` subdirectory.

**Verification.** Source inspection confirms the MediaStore relative path and updated UI strings;
`git diff --check` is clean; GitHub Actions run `53308099188` (commit `d0ec0687`) passed the build,
F6 unit tests, APK payload verification, and stable signing checks. Saving a new report into the
subdirectory on device has not yet been verified on a physical phone; the existing logs were
moved there manually on the test device.

**Conclusion.** Use the dedicated `Downloads/Gallery-F6-NPU/logs` and
`Downloads/Gallery-F6-NPU/releases` directories for local evidence and APKs; do not commit them.

## D13 Config dialog missing-key crash for dynamically added configs

**Problem.** On the Poco F6 with Gemma-4-E2B-it, pressing OK in the model settings dialog crashed
the app with `java.util.NoSuchElementException: Key Visual token budget is missing in the map.`
at `TaskConfigDialog`'s `onOk` handler. The crash repeated in the 2027-01-02 diagnostics report
(`gallery-f6-diagnostics-20270102-170003-npu-compile.txt`, four occurrences), preventing the user
from choosing the NPU accelerator in chat.

**Consequence.** Gemma-4-E2B-it settings could not be applied even though NPU compilation had
succeeded, so the runtime NPU override could not be tested in AI Chat.

**Cause.** `TaskConfigDialog` adds `ConfigKeys.VISUAL_TOKEN_BUDGET` to the model configs and
values asynchronously in a `LaunchedEffect` (`configureVisualTokenBudgetForModel`). `ConfigDialog`
initialized its internal `values` map from `initialValues` only once, so a config added after
initial composition was absent from the map passed to `onOk`, and `TaskConfigDialog` used
`getValue(key)`.

**Fix.** Add the pure helper `populateMissingConfigValues` in `data/Config.kt` to fill missing
keys from `initialValues` or the config default without overwriting existing user edits.
`ConfigDialog` invokes it from `LaunchedEffect(configs, initialValues)` and synchronously before
`onOk`; `TaskConfigDialog` uses default fallbacks instead of `getValue` for old/new values. This
is generic for dynamically added configs, not Gemma-specific. Add `F6NpuConfigDialogValuesTest`
to CI (population from initial values, default fallback, preservation of edits, configs added
after initial composition).

**Verification.** JVM unit tests for the pure helper (`F6NpuConfigDialogValuesTest`) run in the
release unit-test CI step; GitHub Actions run `53308099188` (commit `d0ec0687`) passed the build,
all F6 unit tests, APK payload verification, and stable signing checks. On-device re-test of
Gemma-4-E2B-it settings and NPU chat after installing the rebuilt APK is still pending at the
time of writing.

**Conclusion.** Populate missing dialog config keys rather than assuming every config was present
at initial composition. Re-test Gemma-4-E2B-it NPU chat on device before marking inference
verified.
