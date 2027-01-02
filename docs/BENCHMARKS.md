# Observed on-device latency (not a controlled benchmark)

This page records the on-device evidence collected for the **Gemma3-1B SRQ** NPU path
(`Gemma3-1B-IT_q8_srq_sm8635.litertlm`) on one Poco F6 (SM8635, Hexagon v73) running fork
beta.9 and beta.10, plus beta.10 **Gemma-4-E2B-it** NPU compile/cache observations. These are
**observed UI timings, single compile reports, and compile/cache timings**, not a controlled
benchmark. No repeated trials, token counts, tokens/s, memory profiles, thermal profiles, or
long-prompt measurements were recorded. The Gemma-4-E2B-it compile/cache timings are not token
throughput or generation benchmarks, and on-device inference for that model is not yet verified.

Related documents: [README](../README.md) | [F6_NPU.md](../F6_NPU.md) |
[DEVICE_NOTES](DEVICE_NOTES.md) | [TESTING](TESTING.md) | [DECISIONS](DECISIONS.md)

## Evidence sources (outside git)

The diagnostic reports and screenshots are local evidence kept outside the repository:

- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20261226-083923-npu-compile.txt`
  (beta.9, Gemma3-1B SRQ, NPU JIT compile).
- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20261227-182811-npu-compile.txt`
  (beta.10, Gemma3-1B SRQ, NPU cache hit).
- `/data/data/com.termux/files/home/npu-diag/app-screenshots/screenshot_1.jpg`
  (2026-12-27 18:30:51, beta.10 chat session).
- `/data/data/com.termux/files/home/npu-diag/app-screenshots/screenshot_2.jpg`
  (2026-12-26 08:42:29, beta.9 chat session).
- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162135-npu-compile.txt`
  (beta.10, Gemma-4-E2B-it, NPU JIT compile).
- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162455-npu-compile.txt`
  (beta.10, Gemma-4-E2B-it, NPU cache hit).
- `/storage/emulated/0/Download/Gallery-F6-NPU/logs/gallery-f6-diagnostics-20270102-162255-npu-compile-aborted.txt`
  (aborted compile report from the same date; not a successful measurement).

Both compile reports show `soc=SM8635`, `runtime=LiteRT-LM 0.21.0, LiteRT NPU 2.5.0, QNN 2.53.0`,
`f6_patch=loaded+options_shim`, `target_size_bytes=1024721184`, and
`cacheDir=.../files/npu_compile_cache_v2`. Both builds use versionName `1.0.23` and
versionCode `60`, so the reports do not distinguish beta.9 from beta.10 by version line; build
attribution comes from report/screenshot dates, the compile UI, and the observed session.

## NPU compile and cache-load observations

| Build | Report | Result | Elapsed | QNN contexts | Context binaries | Cache |
| --- | --- | --- | ---: | ---: | ---: | --- |
| beta.9 | `20261226-083923-npu-compile` | JIT compile succeeded; `compiler_plugins_applied=1`, `cached_model_hit=false` | 120,607 ms total (`elapsed_engine_ms=119,459`) | 53 | 52 | 2,010,186,176 bytes (1,918 MB), 1 file |
| beta.10 | `20261227-182811-npu-compile` | Cache hit; `compiled_model.cc:2187 Flatbuffer model initialized from cached model`, `compiler_plugins_applied=0` | 6,422 ms total (`elapsed_engine_ms=4,795`) | 53 | 0 (reused cache) | 2,010,186,176 bytes (1,918 MB), cached |

The beta.9 compile report is the on-device JIT compile result (one plugin applied, 53 QNN
contexts, 52 serialized context binaries, no plugin/op failure). The beta.10 report reused the
same compiled cache and did not recompile the model.

### Gemma-4-E2B-it NPU compile/cache observations (2027-01-02)

These two beta.10 reports (`app=1.0.23 (60) fork=f6-npu`) were recorded on the same Poco F6
(`soc=SM8635`, `f6_patch=loaded+options_shim`, LiteRT-LM 0.21.0, LiteRT NPU 2.5.0, QNN 2.53.0,
`max_tokens=4000`) with `target_name=Gemma-4-E2B-it`, `target_size_bytes=2588147712`, and model
path under
`Android/data/.../Gemma_4_E2B_it/6e5c4f1e395deb959c494953478fa5cec4b8008f/gemma-4-E2B-it.litertlm`.
The model declares `accelerators=GPU/CPU` and `supports_npu=false`, so AI Chat settings offer
only GPU and CPU, while **Compile NPU model** allows compiling it. These are observed
compile/cache timings, not throughput or generation benchmarks.

| Report | Result | Elapsed | QNN contexts | Context binaries | Cache |
| --- | --- | ---: | ---: | ---: | --- |
| `20270102-162135-npu-compile` | JIT compile succeeded; 1 compiler plugin, `cached_model_hit=false` | 100,995 ms total (`elapsed_engine_ms=100,163`), ~101 s | 4 | 4 | 3,398,738,448 bytes (3,242 MB), 5 files total (4 new files, 1,325 MB) |
| `20270102-162455-npu-compile` | Cache hit; LiteRT loaded the compiled model without recompiling (`new_cache_files=0`) | 59,747 ms total (`elapsed_engine_ms=58,901`), ~60 s | 4 | 0 (reused cache) | 3,398,738,448 bytes (3,242 MB), 5 files total |

The current fork beta.10 allowlist (`model_allowlists/1_0_23.json`) includes Gemma-4-E2B-it with
`accelerators: gpu,cpu`; the app fetches the allowlist from the fork's `f6-npu` branch, and the
Hugging Face file is public. The NPU cache is per-device and not shipped in the APK; users must
compile locally via **Compile NPU model**. The aborted report
`gallery-f6-diagnostics-20270102-162255-npu-compile-aborted.txt` is not a successful
measurement and is excluded from the table. The fork decision for a SM8635-only, opt-in,
non-default runtime NPU override for all LiteRT-LM `.litertlm` models is recorded in
[DECISIONS D11](DECISIONS.md#d11-sm8635-runtime-npu-override-for-litert-lm-models).

## Observed AI Chat UI latencies

These are the per-answer completion timings displayed by the Gallery AI Chat UI in the
screenshots. Prompts were short Russian-language messages; model config shown in the screenshots
is `Max tokens: 1024`, `TopK: 64`, `TopP: 0.95`, `Temperature: 1.00`, with the accelerator changed
from CPU to NPU.

| Build | Screenshot | Observed CPU answer | Observed NPU answer | Notes |
| --- | --- | --- | --- | --- |
| beta.9 | `screenshot_2.jpg` (2026-12-26 08:42:29) | 1.4 min | 3.3 s and 2.6 s | Short Russian capital questions; NPU answers were correct (Georgia -> Tbilisi, Armenia -> Yerevan). |
| beta.10 | `screenshot_1.jpg` (2026-12-27 18:30:51) | 1.5 min | 4.7 s | Short Russian greeting; NPU answer was correct and fluent. |

Range observed on NPU: **2.6 s to 4.7 s**; observed CPU timings in the same screenshots:
**1.4 min to 1.5 min**. These are single UI observations on one device and are not a controlled
benchmark.

## Limitations of this evidence

- **Not a controlled benchmark.** No benchmark screen run was recorded, no output token counts
  were captured, and no repeated trials or statistical summary exist. The CPU and NPU answers
  were not always the same prompt (for example, beta.9's CPU prompt asked about Armenia while the
  first NPU prompt asked about Georgia), so the values must not be presented as a measured
  speedup ratio.
- **One device and one firmware.** The observations were made on a Poco F6 (SM8635, Hexagon v73),
  reported as Android 16 / 12 GB RAM. Other devices, SoCs, Android versions, and firmware are
  unverified.
- **Short prompts only.** Only short chat turns were observed. Long prompts, multi-turn context
  growth, prefill-heavy inputs, sustained generation, memory usage, and thermal throttling were
  not measured.
- **Local screenshots are not in git.** The screenshots and reports live outside the repository
  under `Downloads/Gallery-F6-NPU/` and `npu-diag/`. Keep them as local evidence and do not add
  them to git.
- **Historical screenshots excluded.** Older Qwen3_1.7B screenshots from December 23/24 remain
  historical observations from unspecified builds and are not evidence for beta.9/beta.10 or for
  the Gemma3-1B path.
- **Gemma-4 compile/cache only.** The Gemma-4-E2B-it reports are compile/cache observations on
  one device. They do not measure token throughput or generation speed, and on-device inference
  for Gemma-4-E2B-it is not yet verified. Other models made eligible only by the SM8635 runtime
  NPU override are likewise experimental and not verified for inference.
- **No stable-release claim.** The chat evidence covers the primary Gemma3-1B SRQ path; the
  Gemma-4-E2B-it evidence is compile/cache only, and Qwen3.5 SRQ remains experimental/secondary
  and unverified on device. A controlled benchmark and broader validation are still needed
  before any stable-release claim.

## Still needed for a controlled benchmark

Run the Gallery benchmark on the physical Poco F6 with a recorded build, firmware, and diagnostic
report, on both CPU and NPU, with fixed model settings and repeated trials. Record token counts,
prefill/decode timings, memory, thermals, and long-prompt behavior. Until then, only the observed
UI latencies and compile/cache timings above are recorded. For Gemma-4-E2B-it, on-device NPU
inference (answer quality, latency, memory, thermals) and the behavior of the SM8635-only override
still need separate verification; compile/cache success is not a benchmark.
