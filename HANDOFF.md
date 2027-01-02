# Handoff: Poco F6 (SM8635) NPU - Gemma3-1B primary path (`gallery_f6`)

This is the technical handoff for continuing the experimental `f6-npu` work in
`/data/data/com.termux/files/home/gallery_f6`. Read [README.md](README.md),
[F6_NPU.md](F6_NPU.md), and the `docs/` pages before continuing:

- [docs/DEVICE_NOTES.md](docs/DEVICE_NOTES.md) - hardware, runtime versions, pinned hashes,
  model/allowlist facts.
- [docs/DECISIONS.md](docs/DECISIONS.md) - engineering decision log (D1-D13).
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) - symptom-to-fix reference.
- [docs/TESTING.md](docs/TESTING.md) - what CI checks and what still needs a device.

The notes below are investigation context, not proof of an APK fix. Items not marked verified
still require on-device or Termux validation.

## Goal and rules

- Primary goal: close upstream
  [google-ai-edge/gallery issue #857](https://github.com/google-ai-edge/gallery/issues/857)
  (NPU support for SM8635 / Poco F6) by validating the **Gemma3-1B SRQ** path
  (`Gemma3-1B-IT_q8_srq_sm8635.litertlm`) on the Poco F6 NPU (SM8635, Hexagon V73, 4 MB VTCM,
  reported Android 16 / 12 GB). Prefer generic `.litertlm` fixes over model-specific hacks.
- Qwen3.5 SRQ work is experimental and secondary, is not required for issue #857, and is not
  verified on device. Qwen3.5 SRQ NPU experiments have an unresolved CDSP subsystem restart
  (SSR) / error 1003; do not let them block the Gemma3-1B path.
- Stable release only after a controlled benchmark, longer-prompt/thermal validation, and broader
  device/firmware checks follow the recorded Gemma3-1B compile and chat evidence. Build APKs only
  through GitHub Actions.
- Keep heavy logs and test runtimes outside git, under
  `/data/data/com.termux/files/home/npu-diag/`.
- Do not add references to unrelated external runtime projects in the gallery repository. Keep
  changes minimal; first check whether a Maven-plugin option or simpler fix works before adding
  another source patch.
- Thermal safety: any heavy local NPU/QNN run (`run_gen.py`, `probe_run.py`, compile, etc.) must
  run in the foreground through the thermal/memory watchdog, never detached/background:

  ```bash
  python3 scripts/guard_npu_run.py --timeout <120..300> --log <file> -- <cmd>
  ```

  Wait for the phone to cool between compiles. The guard enforces start/kill temperature and
  memory limits from `scripts/guard_npu_run.py`; it is the committed version on the branch, not
  any uncommitted local edit.

## Current repository state

- Upstream base: tag `1.0.23`. `main` is an unmodified upstream mirror; `f6-npu` is the default
  fork branch. Docs baseline commit: `9635dd39` (`qnn: add opt-in content-stable names for
  shareable static weights`).
- Beta.10 (versionCode 60, commit `3c334521`) is published as pre-release
  `v1.0.23-f6-npu-beta.10` with the CI-built APK `app-release.apk` (SHA-256
  `933ebef00147fd9cc254133fbf452ce71a865c7aa9011b724e86a27dee5e8888`, CI run `51909230508`,
  artifact `gallery-f6-npu` id `17897397001`). Beta.9 (`6f38ca61`) remains available as an
  earlier pre-release. Both beta.9 and beta.10 report `versionCode = 60`.
- The release APK workflow `.github/workflows/build_android.yaml` still uses the Maven
  `litert-npu-runtime-qualcomm-2.5.0.aar` plugin (969,880 bytes), patched by
  `scripts/patch_f6_qnn_plugin.py` to reject `DynamicUpdateSlice`, plus the patched
  LiteRT-LM 0.21.0 JNI and QNN 2.53.0 stack.
- `.github/workflows/build_qnn_plugin.yaml` is a manual workflow that builds a source-built QNN
  plugin from LiteRT `v2.5.0` and a matching source-built `libLiteRt.so`; it is **not**
  integrated into the APK workflow. The source-built plugin has `DT_NEEDED: libLiteRt.so` and
  needs the paired runtime library, so it cannot simply replace the Maven plugin in the APK.
- The app has in-app logcat/diagnostics (no `adb` needed), a foreground compile service, a
  crash-safe compile journal, and beta.10's **Compile NPU model** dialog in the navigation
  drawer. See [docs/DEVICE_NOTES.md](docs/DEVICE_NOTES.md) for details.
- Because beta.9 and beta.10 share versionName `1.0.23` and versionCode `60`, the report line
  `app=1.0.23 (60) fork=f6-npu` alone does not distinguish them. Check the compile UI as well:
  beta.10 has the **Compile NPU model** dialog in the navigation drawer. Do not assume an
  over-install happened just because the version code matches.
- Primary path for issue #857: **Gemma3-1B SRQ**. On-device beta.9/beta.10 compile and
  short-prompt chat on the physical Poco F6 are recorded (reports/screenshots outside git; see
  [BENCHMARKS](docs/BENCHMARKS.md)); a controlled benchmark, longer prompts, and other
  devices/firmware remain pending. Qwen3.5 SRQ is experimental/secondary, not required for issue
  #857, and unverified on device (unresolved CDSP SSR/err 1003).
- Gemma-4-E2B-it NPU compile/cache observations (beta.10, 2027-01-02) are recorded in local
  `Downloads/Gallery-F6-NPU/logs` reports: first JIT compile in 100,995 ms (~101 s; 1 compiler
  plugin, 4 QNN contexts,
  4 context binaries, 4 new cache files / 1,325 MB in a 5-file 3,398,738,448-byte / 3,242 MB
  cache) and a cache hit in 59,747 ms (~60 s; `new_cache_files=0`). These are observed
  compile/cache timings, not token throughput or generation benchmarks; on-device inference for
  Gemma-4-E2B-it is not yet verified. The model declares `accelerators=GPU/CPU`,
  `supports_npu=false`, and AI Chat settings offer only GPU/CPU while **Compile NPU model** can
  compile it. Fork decision
  [D11](docs/DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models): on SM8635 only,
  add NPU as an extra opt-in accelerator appended at the end of the list for all LiteRT-LM
  `.litertlm` models (allowlist and imported), never default and preserving existing order/default
  and `visionAccelerator`; models already declaring NPU keep their order; the compile dialog labels
  F6-override-eligible models `NPU allowed (F6 override)` rather than `NPU not declared`; other
  SoCs are unchanged/out of scope.

## Verified history vs open state

Verified in repository docs/CI/on-device diagnostics (details and links in
[DECISIONS](docs/DECISIONS.md)):

- D1: SM8550 precompiled model needs 8 MB VTCM and fails on SM8635; SM8635 uses the SRQ model.
- D2: `libf6npu_patch.so` flips the QNN 2.53 SM8635 FP16 capability byte; Termux Gemma3-270M SRQ
  validation succeeded.
- D4: LiteRT-LM 0.21.0 JNI patch enables the compiler plugin directory; beta.6 on-device compile
  loaded the plugin.
- D5: beta.7 on-device compile succeeded with 27 contexts/27 serialized context bins and no crash.
- D6: beta.8 dispatch options shim removed the per-run `LiteRtOptions` error on device.
- D7: beta.8 NPU chat was incoherent due to the Gemma2-only DUS lowering corrupting Gemma3 KV
  caches. Beta.9 rejects DUS at `0x5d610` and moves cache to `npu_compile_cache_v2`. Termux
  validation produced 53 QNN contexts and correct answers. On-device beta.9 report
  `20261226-083923-npu-compile` shows JIT compile success in 120,607 ms with 1 plugin, 53 QNN
  contexts, 52 context binaries, and a 2,010,186,176-byte cache; beta.10 report
  `20261227-182811-npu-compile` shows a cache hit in 6,422 ms (`elapsed_engine_ms=4,795`), 53
  QNN contexts, and `f6_patch=loaded+options_shim`. Screenshots show correct Russian answers on
  NPU at observed UI timings 3.3 s/2.6 s (beta.9) and 4.7 s (beta.10) vs 1.4/1.5 min CPU
  (single-device observed UI timings, not a controlled benchmark).
- D8: beta.10 moved compilation to the drawer dialog; CI passed and pre-release
  `v1.0.23-f6-npu-beta.10` was published with SHA-256
  `933ebef00147fd9cc254133fbf452ce71a865c7aa9011b724e86a27dee5e8888`.
- D9: Qwen3-1.7B and Qwen3.5-4B fail QNN prepare on the Maven plugin (on-device beta.10 reports
  recorded in `F6_NPU.md`); the baseline README lists Qwen3.5-2B as failing, but no exact per-op
  error is recorded in `F6_NPU.md`.
- D10: Gemma3-1B SRQ is the primary path for issue #857. On-device beta.9/beta.10 compile and
  short-prompt chat are recorded; controlled benchmark and broader validation are still pending.
  Qwen3.5 SRQ is experimental/secondary, unverified on device, and has an unresolved CDSP
  SSR/err 1003.
- D11: SM8635-only runtime NPU override decision for all LiteRT-LM `.litertlm` models (allowlist
  and imported): append NPU as an extra opt-in accelerator, never default, preserving order/default
  and `visionAccelerator`; models that already declare NPU keep their order; compile dialog labels
  override-eligible models `NPU allowed (F6 override)`; other SoCs unchanged. Verified only as
  compile/cache so far: beta.10 Gemma-4-E2B-it reports
  `20270102-162135-npu-compile` (JIT, 100,995 ms, 4 QNN contexts, 4 context binaries) and
  `20270102-162455-npu-compile` (cache hit, 59,747 ms, `new_cache_files=0`, 5 cache files);
  `20270102-162255-npu-compile-aborted` is an aborted report and not a successful measurement.
  Inference for Gemma-4-E2B-it is not yet verified; the cache is per-device and not shipped in the
  APK.
- D12: `NpuDiagnostics` saves reports under `Downloads/Gallery-F6-NPU/logs/`; release/CI APKs are
  kept under `Downloads/Gallery-F6-NPU/releases/`. Existing local logs and APKs were moved into
  those subdirectories on the test phone. On-device saving to the new subdirectory is not yet
  re-verified after installing the rebuilt APK.
- D13: fixed the `Key Visual token budget is missing in the map` crash when applying Gemma-4
  settings. `populateMissingConfigValues` fills keys for configs added asynchronously, with
  `TaskConfigDialog` default fallbacks. `F6NpuConfigDialogValuesTest` covers the helper.
- Post-beta.10 commits on `f6-npu`: `833ce446` (runtime NPU override), `8283f3e8` (docs),
  `d74d8903` (config dialog missing-key fix), `d0ec0687` (diagnostics subdirectory). GitHub Actions
  run `53308099188` for `d0ec0687` passed build, all three F6 unit-test classes, APK payload
  verification, and stable signing checks. CI APK: 176,471,233 bytes, SHA-256
  `e0e81badca3333451b51d70cd95e985ab043c035179f6329216360ce3cf97d68`, saved at
  `/storage/emulated/0/Download/Gallery-F6-NPU/releases/gallery-f6-npu-d0ec0687.apk`.
  On-device re-test of the rebuilt APK (Gemma-4 settings and NPU chat, new diagnostic report path)
  is pending.

## Local screenshots (outside git)

Local screenshots under `/data/data/com.termux/files/home/npu-diag/app-screenshots/` (outside
git):

- `screenshot_1.jpg` (2026-12-27 18:30:51, beta.10) and `screenshot_2.jpg` (2026-12-26 08:42:29,
  beta.9) show current Gemma3-1B AI Chat sessions with CPU->NPU switching and correct Russian
  answers. They support the observed UI timings recorded in [BENCHMARKS](docs/BENCHMARKS.md):
  4.7 s (beta.10) and 3.3 s/2.6 s (beta.9) on NPU vs 1.5/1.4 min CPU. They are uncontrolled
  single-device observations, not a controlled benchmark, and must not be presented as token/s,
  thermal, or long-prompt measurements.
- The older Qwen3_1.7B screenshots (December 23/24, including garbled NPU output) remain
  historical observations from unspecified old builds and uncontrolled runs. Do not treat them
  as beta.9/beta.10 verification, on-device proof for the current APK, or benchmark numbers.
  Re-verify any Qwen observation on the current APK with a recorded device/build/diagnostic
  report.

## Qwen investigation notes (experimental/secondary)

These notes are secondary research, not the primary path for issue #857. Qwen3.5 SRQ on NPU is
experimental and not verified on device; Qwen3.5 SRQ NPU experiments have an unresolved CDSP
subsystem restart (SSR) / error 1003. They come from the previous session and local `npu-diag`
logs/runtimes; re-verify older notes before relying on them:

1. **Maven plugin (beta.10)** compiles Gemma3-1B, but fails on Qwen:
   - Qwen3-1.7B fails on `q::QNN_RmsNorm` (`0x3ea`), `0 compiler plugins were applied
     successfully`, and falls back to CPU/GPU.
   - Qwen3.5-4B: `qnn_partition_0` finalized `0x0`; `qnn_partition_1` fails on
     `q::flat_from_vtcm` (`0x3ea`) in `ElementWiseMultiply_146628`. Earlier failing patterns
     noted: `q::Concat` 32 MB `[1,32,1024,128]` and 16 MB `[1,32,16,4096]`,
     `q::Mul [1024,16,2,128]` (8192 sub-ops), `q::ConvLayer.fpmatmul` (9216 sub-ops).
   - Qwen3.5-2B: handoff notes describe ~25,703 ops in SG0, many concats (1175 two-input,
     36x16-input, 20x4-input), axes 2/3/1, and F32-weight FC `[32,2560]`. A specific beta.10
     failure report is not in `F6_NPU.md`.

2. **Source-built plugin (`build_qnn_plugin.yaml`, scripts in `scripts/`)** applies generic
   patches:
   - `dynamic_update_slice_op_builder.cc` - DUS lowering via ScatterElements/copy.
   - `fully_connected_op_builder.cc` - INT16 a16w8 FC instead of FP16/HMX (FP16/HMX on V73
     produced all-zero results in experiments), plus splitting FC with `N > 32768` into balanced
     chunks (with `QNN_OP_CONCAT` and `CreateStaticTensorWithSuffix(..., copy_data=false)`).
   - `cumsum_op_builder.cc`, `patch_select_op_builder.py`,
     `patch_f32_elementwise.py`, `patch_partial_npu.py`, `patch_shared_weight_names.py`,
     `patch_transpose_concat.py`, plus the workflow's `kRmsNorm` marker rename and IR-backend
     guard edit.
   - Default partial-NPU budget is 384 MiB per partition; optional experiment environment
     switches in `patch_partial_npu.py` include `F6_NPU_FORCE_JIT`, `F6_NPU_FORCE_WEIGHT_SHARING`,
     `F6_NPU_SHARE_BY_CONTENT`, `F6_NPU_FORCE_HTP_WEIGHT_SHARING`, `F6_NPU_EVICT_WEIGHTS`, and
     `F6_NPU_MAX_WEIGHTS_MB`. `F6_NPU_SHARED_WEIGHT_NAMES` enables content-stable names in
     `patch_shared_weight_names.py`.
   - The workflow's source-built plugin still had Qwen3-1.7B prefill failing on QNN VTCM limits
     (`q::Concat`/Softmax tiling requiring 8 MB > 4 MB) in previous notes.

3. **Hexagon V73 / QNN specifics recorded in the handoff**:
   - Per-channel INT16 FC with `N > 32768` broke (`q::NullRequant`, all-zero, or
     `std::bad_alloc`); `N <= 32768` was correct.
   - More than roughly 54 unique QNN contexts / insufficient DSP memory led to
     `qnn_partition_27` DMA 1003 or `Error 6020`.
   - With `max_num_tokens=2048`, QNN TCM migration gave
     `q::*InputSlice ... Requires 8388608 bytes` (8 MB tile > 4 MB VTCM). At 1024 those errors
     did not appear. `vtcm4` is required.
   - In the `libqnn_soc_preload.so` experiments, `QNN_FINALIZE_MULTI` applies prepare options
     such as `const_prop_parallel_threads` and `const_prop_temp_gc_mb`.

4. **Qwen3-1.7B graph 257 failure hypothesis**:
   - Previous notes attribute the failure to exhausting `vm.max_map_count` (~65,530), not RAM.
     In `npu-diag/logs/qwen17_mtrace6.log`, `malloc(16640)` occurred at `maps=65951`.
   - `/proc/self/maps` had tens of thousands of `---p` guard + `rw-p` pairs from
     `[anon:scudo:secondary]`. Single-threaded allocation tests stayed in primary regions;
     multi-threaded allocation in a worker thread created thousands of secondary mappings.
   - Suspected cause: `const_prop` allocations from worker threads (Scudo secondary regions).
     `const_prop_parallel_threads=1` still creates a one-thread pool. The first thing to test is
     `const_prop_parallel_threads=0`; a run was attempted but no
     `npu-diag/logs/qwen17_cp0.log` was produced/retained. If it helps, consider passing the
     option through dispatch/finalize options in the APK.
   - Alternatives if the option is unavailable/ineffective: reduce graph size/allocation count,
     repartition, drop unnecessary split patches, or change allocator behavior (harder in the APK
     without preload hooks).
   - Qwen3-1.7B has never had a successful NPU compile in Gallery according to old `Downloads`
     reports; do not spend time revisiting contradictory historical claims. Focus on the current
     models.

5. **Other recorded experiment details**:
   - `QNN_FINALIZE_MULTI` string
     `const_prop_parallel_threads=1,const_prop_temp_gc_mb=64` was applied; the log showed
     `const_prop thread pool created with threads: 1`. `memory_alloc_limit` is init-graph-only
     and ignored through `QNN_FINALIZE_MULTI` (remained 3584 MB).
   - `enable_const_memgroups=1` printed init option 1 then became `=0` in `options.cc`; effect
     unconfirmed.
   - `QNN_FINALIZE_KEY=python_out QNN_FINALIZE_TYPE=1544 QNN_FINALIZE_STR=/abs/path` was the
     working pydump method (multi did not write dumps).
   - `QNN_VTCM_MB` was a separate preload env for device/graph VTCM;
     `vtcm_size_for_tiling=8` is not a fix (8 MB > 4 MB).
   - Qwen17 allocation traces showed no significant `aligned_alloc`/`posix_memalign`/`calloc`
     spikes (trace11: malloc ~874k, calloc 1604, memalign 0, posix 7); the map spike came from
     worker-thread `malloc` in Scudo secondary.
   - `libLiteRtDispatch_Qualcomm.so` in some experimental Termux runtimes was stock/unpatched by
     `libf6npu_patch.so`; only the APK path loads the helper. Do not mix runtimes.
   - With `central_tiler_min_tiling=1`, Qwen3-1.7B removed the `std::bad_alloc` in
     `graph_prepare` stage 1 (compile ~48 s) but then hit `q::flat_from_vtcm`
     (`graph_prepare failed 12`) and fell back to CPU.
   - Qwen3.5-4B tiling reproducer: `npu-diag/probe_ops/pattern_mulsum.tflite`
     (Reshape -> duplicate Concat -> Reshape -> Mul(self) -> Sum axis=3). Without options:
     `Tiling of op ... (q::Add)` and `(q::Mul)` 8192 sub-ops, tile `[1,8,2,32]`,
     `in_runlist=79311`, 37632 vec, ~24 s. With
     `QNN_FINALIZE_MULTI=central_tiler_min_tiling=1`: 0 tiling warnings,
     `in_runlist=8851`, 1898 vec, ~8 s, correct output.
   - A full Qwen3.5-4B run with `central_tiler_min_tiling=1` was interrupted by phone
     overheating; no final prepare result was recorded.

## Local Termux test environment

- Runtime used for plugin test work (branch plugins around `8fc1df57`/later): check
  `/data/data/com.termux/files/home/npu-diag/npu-runtime/` for the current directory
  (`runtime-test-int16-nocopy`, `runtime-test-fafee-optkey`, etc.). Each should contain
  `libLiteRtCompilerPlugin_Qualcomm.so`, `libLiteRt.so`, `libQnnHtp*`,
  `libQnnHtpPrepare.so`, and `libLiteRtDispatch_Qualcomm.so`.
- Generation command shape (verify exact scripts/parameters in `npu-diag/`):
  ```bash
  cd /data/data/com.termux/files/home/npu-diag
  env LD_LIBRARY_PATH=<rt> ADSP_LIBRARY_PATH=<rt> \
    LD_PRELOAD=$PWD/libqnn_soc_preload.so MAX_NUM_TOKENS=128 \
    python3 run_gen.py /storage/emulated/0/Documents/llms/<model>.litertlm npu <rt> \
    "prompt" 32
  ```
  Use a fresh `LITERT_CACHE_DIR` between tests; otherwise an old compiled context is reused.
- Probe runner: `probe_run.py probe_ops/<x>.tflite <rt> <cache> --lib <rt>/libLiteRt.so
  --dims ... --odims ...`; CPU reference uses the default `py018/litert_lm/liblitert-lm.so`
  runtime.
- `npu-diag/logs/` contains prior Qwen17/Qwen3.5-4B/2B logs, `Downloads/Gallery-F6-NPU/logs`
  reports, pydump dumps,
  allocation traces (`libmalloc_trace*.so`), and launch scripts. `npu-diag` is not in git.
- `/tmp` is unavailable; `/data/data/com.termux/files/usr/tmp/opencode` may be cleaned.
  Persist durable files under `npu-diag/`.

## Next steps

1. Read the current docs and check `git log --oneline -15` plus the two workflows
   (`build_android.yaml`, `build_qnn_plugin.yaml`) before changing anything.
2. Primary path for issue #857: Gemma3-1B SRQ on-device compile and short-prompt chat for
   beta.9/beta.10 are recorded in `Downloads/Gallery-F6-NPU/logs` reports and local screenshots
   (see
   [BENCHMARKS](docs/BENCHMARKS.md)). Remaining: run a controlled benchmark on the physical Poco
   F6 (CPU and NPU, repeated trials, token counts, long prompts, thermal/memory) and validate
   other firmware/devices if claiming broader support. Do not add benchmark numbers without a
   measured run; update docs only with verified results.
3. For D11 (SM8635-only opt-in NPU override), verify on-device inference for Gemma-4-E2B-it and
   other override-only `.litertlm` models, confirm NPU remains opt-in/non-default with accelerator
   order and `visionAccelerator` preserved, and check the compile dialog label
   `NPU allowed (F6 override)`. Only compile/cache is verified so far; these are not benchmarks.
4. Keep Qwen3.5 SRQ work experimental and secondary. It is not required for issue #857 and has
   no verified on-device result; its NPU experiments have an unresolved CDSP subsystem restart
   (SSR) / error 1003. Track and investigate that blocker separately without delaying the
   Gemma3-1B path.
5. If continuing the experimental Qwen work, collect the latest on-device reports/logs for
   Qwen3.5-4B and Qwen3.5 SRQ (Maven plugin and source-built plugin) and list failing
   ops/types/shapes/partitions; do not rely only on old summaries.
6. Analyze the Qwen3.5-4B `.litertlm` graph structure (subgraphs, op types, especially
   `flat_from_vtcm`, `Concat`, `ElementWiseMultiply`/`Mul`, F32-weight FC, attention/rope,
   quantize) and check missing op builders or V73 TCM/tiling issues.
7. Check `const_prop_parallel_threads=0` on Qwen3-1.7B if still relevant; apply findings to
   Qwen3.5-4B. Run Qwen3.5-4B with a fresh cache and `MAX_NUM_TOKENS=128` under the guard and
   analyze the first real finalize/prepare failure.
8. Fix the cheapest generic blockers first (QNN options, partitioning, minimal lowerings); do
   not add patches unless a Maven-plugin option cannot solve it more simply.
9. Only after the experimental Qwen model compiles/runs on NPU: verify answer quality and FC
   scales, run 128/512/1024 and a benchmark, re-verify Gemma3-1B SRQ, integrate only verified
   changes into the APK workflow, bump `versionCode` (next beta.11), update
   `scripts/verify_f6_apk.py`, and update `README.md`, `F6_NPU.md`, and the `docs/` pages. Keep
   Gemma3-1B SRQ as the primary release path.
