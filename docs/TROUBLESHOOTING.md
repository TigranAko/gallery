# Troubleshooting

**Start here:** the engineering rationale for each fix is in
[`docs/DECISIONS.md`](DECISIONS.md). Device/runtime values are in
[`docs/DEVICE_NOTES.md`](DEVICE_NOTES.md). Verification expectations are in
[`docs/TESTING.md`](TESTING.md).

Related documents: [README](../README.md) | [DECISIONS](DECISIONS.md) |
[DEVICE_NOTES](DEVICE_NOTES.md) | [TESTING](TESTING.md) | [F6_NPU.md](../F6_NPU.md)

## Collect diagnostics first

You do not need `adb` or `READ_LOGS`. The fork captures its own logcat and writes reports to
public `Downloads/Gallery-F6-NPU/logs/`:

1. Open **Settings -> Save diagnostic logs**.
2. Look for `Downloads/Gallery-F6-NPU/logs/gallery-f6-diagnostics-<timestamp>-<reason>.txt`.
3. Compile runs also write reports automatically:
   - `npu-compile` on success,
   - `npu-compile-failed` on failure,
   - `npu-compile-aborted` on the next launch when a previous compile did not finish cleanly.
4. In the report, check:
   - `app=1.0.23 (60) fork=f6-npu` (current builds; beta.9 and beta.10 share this line, so use
     the compile UI to distinguish beta.10),
   - `f6_patch=...` (expected on Poco F6: `loaded+options_shim`),
   - `compiler_plugins_applied`, `qnn_contexts_created`, `serialized_context_bins`,
     `no_compiler_library_dir_set`, failed ops, `QnnGraph_finalize` status,
   - the compile journal and native crash markers sections,
   - the app-only logcat section.

The app's internal compile journal is stored at `cache/diagnostics/npu-compile-timeline.txt`;
the report includes its relevant sections.

## Symptom reference

| Symptom / error text | Likely cause | Where to look |
| --- | --- | --- |
| `No compiler library dir set` or silent CPU fallback | Unpatched LiteRT-LM JNI (or wrong APK) | [No compiler library dir set](#no-compiler-library-dir-set--silent-cpu-fallback) |
| `Failed to find Qualcomm options in LiteRtOptions` / `Failed to set dispatch invocation options: 6` / `Node number 79 (DELEGATE) failed to invoke` | Dispatch options shim not active (pre-beta.8 or helper not loaded) | [Qualcomm run options error](#failed-to-find-qualcomm-options-in-litertoptions) |
| `error=3110` / `The SocModel doesn't support FP16` | QNN 2.53 SM8635 FP16 capability patch not loaded | [FP16 validator error 3110](#error3110--the-socmodel-doesnt-support-fp16) |
| Incoherent answers / KV corrupted / prefill `3110` | Gemma2-only DUS lowering or stale beta.8 cache | [KV corruption and DUS](#incoherent-output--kv-cache-corruption--qnn-error-3110-during-prefill) |
| `Request feature vtcm size with value 8388608 unsupported` / `Failed to create QNN context: 5005` | Downloaded the SM8550 precompiled model | [VTCM 5005](#request-feature-vtcm-size-with-value-8388608-unsupported--qnn-context-5005) |
| Compile seems to reuse an old broken graph | Stale compile cache | [Stale cache](#stale-compile-cache) |
| Qwen model compile fails in QNN prepare | Known limitation of the Maven plugin; experimental/secondary, not required for issue #857 | [Qwen models](#qwen-models-fail-to-compile) |
| Qwen3.5 SRQ NPU experiment fails with CDSP SSR/err 1003 | Experimental/secondary path with unresolved blocker; not required for issue #857 | [Qwen models](#qwen-models-fail-to-compile) |
| Compile process killed / no report / `npu-compile-aborted` | LMK, memory/thermal pressure, or native crash | [Compile aborted](#compile-aborted-or-process-killed) |
| NPU runtime cannot load on some firmware | Possible firmware/SELinux restriction | [Firmware and SELinux](#firmware-and-selinux-limitations) |

## No compiler library dir set / silent CPU fallback

**Symptom.** The app reports `No compiler library dir set` in the compile report or logcat, or
the compile finishes with no QNN contexts and the model runs on CPU.

**Cause.** LiteRT-LM 0.21.0's JNI only sets the dispatch library directory and never calls
`SetLitertCompilerLibDir`. Without the beta.6+ JNI patch at `0x5eb414`, the compiler plugin
directory remains empty. See [D4](DECISIONS.md#d4-litert-lm-jni-compiler-library-directory).

**How to check.**
- In the compile report: `no_compiler_library_dir_set=true`,
  `compiler_plugins_applied=0`, no QNN contexts/cache hit, or a failure message saying the model
  would run on the CPU.
- Check the APK/library hash in the report's "Key library hashes" section against
  [DEVICE_NOTES](DEVICE_NOTES.md#runtime-stack).

**What to do.**
- Install a beta.6 or newer APK built by this fork's workflow (the latest published pre-release
  is beta.10).
- If building locally, ensure the CI patch step ran (`patch_f6_litertlm_jni.py`) and
  `verify_f6_apk.py` passed.
- Do not trust "engine initialized" on its own; require `compiler_plugins_applied` and QNN
  contexts (or a cache hit) in the report.

## Failed to find Qualcomm options in LiteRtOptions

**Symptom.**
```text
Failed to find Qualcomm options in LiteRtOptions
Failed to set dispatch invocation options: 6
Node number 79 (DELEGATE) failed to invoke
```

**Cause.** LiteRT-LM 0.21.0 passes per-run `LiteRtOptions` without a Qualcomm payload. Dispatch
2.5.0 returns status `6` (`NotFound`) instead of `5` (`Unsupported`). Beta.8+ installs a shim in
`libf6npu_patch.so` that maps `6` to `5`. See
[D6](DECISIONS.md#d6-qualcomm-dispatch-run-options-shim).

**How to check.**
- Report line `f6_patch=...`: expected `loaded+options_shim` on Poco F6 (API >= 31,
  `Build.SOC_MODEL=SM8635`).
- If it says `not applicable`, `not loaded`, or only `loaded`, the helper/shim is not active.
- Check the APK report includes the expected `libf6npu_patch.so` size/hash from
  [DEVICE_NOTES](DEVICE_NOTES.md#runtime-stack).

**What to do.**
- Use beta.8 or newer on a Poco F6 (SM8635). Reboot/reinstall if the app is not loading the
  helper, then save diagnostics.
- If the error persists with `loaded+options_shim`, attach the diagnostic report to a bug report;
  do not update QNN/dispatch independently.

## error=3110 / The SocModel doesn't support FP16

**Symptom.** QNN offline op validation rejects float/INT16 ops with `error=3110`, or logs
`The SocModel doesn't support FP16`; the compiler plugin falls back to CPU.

**Cause.** QNN 2.53 marks SM8635 as non-FP16 in its `SocInfo` table. `libf6npu_patch.so` flips the
capability byte at `+0x2d` in `libQnnHtpPrepare.so` before QNN initialization. See
[D2](DECISIONS.md#d2-sm8635-fp16-capability-patch).

**How to check.**
- Report line `f6_patch=not loaded` or `not applicable`.
- Check the library hashes in the report against [DEVICE_NOTES](DEVICE_NOTES.md#runtime-stack),
  especially `libQnnHtpPrepare.so` and `libf6npu_patch.so`.
- Confirm the device reports `SM8635`; the helper is intentionally inactive on other SoCs.

**What to do.**
- Install the beta.5+ APK matching the pinned QNN 2.53.0 stack. Do not replace QNN libraries
  manually.
- Close and reopen the model compile/chat after reinstalling so the helper loads before any NPU
  engine is created.
- If hashes match and the error remains, collect diagnostics and attach the report; on-device
  beta.9/beta.10 Gemma3-1B SRQ compile succeeded with this helper (`f6_patch=loaded+options_shim`).

## Incoherent output / KV cache corruption / QNN error 3110 during prefill

**Symptom.** NPU chat produces grammatical but wrong/gibberish answers (for example, the beta.8
report's `The capital of course to answer is the capital of France has a...`), or prefill fails
QNN validation with `3110` while decode fills the KV cache across all positions.

**Cause.** The Maven 2.5.0 compiler plugin's `DynamicUpdateSlice` lowering assumes a Gemma2 layout
(time axis dimension 1). Gemma3 uses dimensions 2/3, so the lowering overwrites the KV cache.
Beta.9 patches the plugin to reject DUS (keeping it on the CPU kernel) and moves the cache to
`npu_compile_cache_v2`. See
[D7](DECISIONS.md#d7-gemma3-kv-cache-corruption-and-dynamicupdateslice).

**How to check.**
- Report `f6_patch` should be `loaded+options_shim` (this is separate from the DUS patch).
- Check the report's `libLiteRtCompilerPlugin_Qualcomm.so` hash against
  [DEVICE_NOTES](DEVICE_NOTES.md#runtime-stack)
  (`cfed95...` is the DUS-patched Maven plugin).
- Check `cacheDir=.../files/npu_compile_cache_v2` in the compile report and expect 53 QNN
  contexts (and 52 serialized context binaries in the on-device beta.9 report) for Gemma3-1B SRQ.

**What to do.**
- Install beta.9 or newer; on first launch it deletes the legacy `files/npu_compile_cache`
  directory automatically.
- Recompile with **Compile NPU model** and verify the report shows 53 contexts and 52 serialized
  context binaries (as in the beta.9 on-device report), or a cache hit with 53 contexts (as in the
  beta.10 on-device report).
- If using the experimental source-built plugin (not in the release APK), keep its matching
  `libLiteRt.so` pair and do not mix it with the Maven plugin.

## Request feature vtcm size with value 8388608 unsupported / QNN context 5005

**Symptom.**
```text
Request feature vtcm size with value 8388608 unsupported
Failed to create context from binary with err 0x138d
Failed to create QNN context: 5005
```

**Cause.** The SM8550 precompiled model (`Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm`, 690,143,232
bytes) embeds QNN contexts that need 8 MB VTCM. SM8635/Poco F6 has 4 MB VTCM. See
[D1](DECISIONS.md#d1-sm8635-vtcm-mismatch).

**How to check.**
- The downloaded file name/size. The SM8635 file must be
  `Gemma3-1B-IT_q8_srq_sm8635.litertlm`, 1,024,721,184 bytes, SHA-256
  `16430b9e535c072ded4010bc92506d0c75837d4ad0e4624ca743a656e493e682`.
- Device model/SoC: Poco F6, `SM8635`.

**What to do.**
- Delete the old SM8550 `.litertlm` from the app/model list and download
  `Gemma3-1B-IT NPU` again so the allowlist fetches the SM8635 SRQ asset from the GitHub Release
  (no Hugging Face token needed).
- Compile it on the phone with **Compile NPU model**.

## Stale compile cache

**Symptom.** A model compiles quickly or continues to behave like an older broken build; the
report shows a cache hit or old cache files.

**Cause.** Compiled NPU graphs are persistent and shared between compile and chat. Beta.8 and
older stored the broken DUS decode graph in `files/npu_compile_cache`.

**How to check.**
- In the report, check `cacheDir=...` and `cache_bytes`/`cached_model_hit`.
- Current builds must use `files/npu_compile_cache_v2`; legacy `files/npu_compile_cache` is
  removed on first launch. See [D7](DECISIONS.md#d7-gemma3-kv-cache-corruption-and-dynamicupdateslice).

**What to do.**
- Update to beta.9 or newer and launch once while storage is available so the legacy cache is
  deleted.
- If a cache is still suspect, clearing the app's storage removes the app-owned cache and also
  removes downloaded/imported models; re-download the model afterward. Do not delete unrelated
  files in shared storage.

## Qwen models fail to compile

**Not the primary path.** The primary path for upstream issue #857 (SM8635 / Poco F6 NPU support)
is **Gemma3-1B SRQ**. Qwen models are optional experimental/secondary research, are not required
for issue #857, and Qwen3.5 SRQ on NPU is unverified on device. Qwen3.5 SRQ NPU experiments have
an unresolved CDSP subsystem restart (SSR) / error 1003.

**Symptom.** Compiling a Qwen `.litertlm` model on NPU fails or falls back to CPU/GPU. Recorded
beta.10 examples on the Maven plugin:
- `Qwen3_1.7B.litertlm`: `q::QNN_RmsNorm`, `QnnGraph_finalize status 0x3ea`,
  `0 compiler plugins were applied successfully` (report `20261227-183144-npu-compile-failed`).
- `Qwen3.5-4B_int8.litertlm`: `qnn_partition_0` finalized `0x0`, `qnn_partition_1` failed on
  `q::flat_from_vtcm` (`0x3ea`) (report `20261227-183641-npu-compile-aborted`).
- Qwen3.5 SRQ NPU experiments also have an unresolved CDSP SSR/err 1003 and no verified
  on-device result.
- The baseline README at `9635dd39` listed Qwen3.5-2B/4B as failing in QNN prepare on the Maven
  plugin; `F6_NPU.md` has concrete beta.10 reports only for Qwen3-1.7B and Qwen3.5-4B, and no
  per-op error for the 2B model.

**Cause.** Known limitation of the Maven 2.5.0 compiler plugin on V73; the branch's source-built
plugin workflow and patches are experimental and not integrated into the APK. See
[D9](DECISIONS.md#d9-qwen-model-compile-failures).

**How to check.**
- Report's `compiler_plugin_failed`, `failed_ops`, and `qnn_finalize_failure` fields.
- Confirm you are on the release APK workflow (Maven plugin), not a manually built experimental
  plugin artifact.

**What to do.**
- Do not expect Qwen models to run on the NPU with the current APK. Collect and attach the
  diagnostic report; use the CPU/GPU path for those models instead.
- Prioritize the Gemma3-1B SRQ primary path for issue #857. Treat Qwen3.5 SRQ work as optional
  experimental/secondary research and do not block release verification on it.
- The experimental `build_qnn_plugin.yaml` artifact is for investigation only and requires the
  paired source-built `libLiteRt.so`; there is no verified on-device Qwen NPU result yet.

## Compile aborted or process killed

**Symptom.** Compilation disappears, the app process dies, or the next launch saves a
`npu-compile-aborted` report. There may be no cache file.

**Cause.** The 1B JIT compile can use several GB of RAM/IOVA and take minutes; low-memory killer
(LMK), thermal pressure, background freezing, or a native crash can terminate it. Beta.7 added a
foreground service, compile journal, and native crash markers. See
[D5](DECISIONS.md#d5-foreground-compile-diagnostics).

**How to check.**
- Inspect the aborted report's compile journal (`event=finished` missing), native crash marker
  section, `mem_avail_mb`, and the report reason.
- Check free storage/RAM before retrying (compile UI requires at least 1 GiB or 2x model size
  free storage, and at least 512 MiB available RAM).

**What to do.**
- Close other heavy apps, ensure storage/RAM headroom, and keep the compile running from the
  foreground notification; do not run concurrent QNN compiles.
- Wait for the phone to cool before retrying; thermal throttling/overheating can destabilize long
  runs.
- A 4B model may not fit a 12 GB phone; use a smaller model or CPU backend.
- Attach the diagnostic report when reporting a crash.

## Firmware and SELinux limitations

**Symptom.** The NPU runtime cannot load on some firmware; a possible cause is a firmware/SELinux
policy denying vendor DSP/sysfs access.

**Cause.** Some firmware/SELinux policies deny access to vendor DSP or sysfs paths. Firmware is
not pinned or verified by this fork. No unsigned-PD-specific workaround exists in this repository.
See [DEVICE_NOTES](DEVICE_NOTES.md#firmware-and-hardware-limitations).

**How to check.**
- The app report contains only the app's own logcat (filtered with `--pid`), not kernel audit
  records; check `avc: denied` lines separately with `adb logcat` or kernel logs on the device.
- Also search the report logcat for library load errors or QNN/vendor initialization failures.
- Confirm the device is a Poco F6 (SM8635) and the APK library hashes match
  [DEVICE_NOTES](DEVICE_NOTES.md#runtime-stack).

**What to do.**
- Use the CPU backend for that firmware/device.
- Save diagnostics and report the device/firmware combination; NPU operation on other firmware
  versions must be verified separately.
