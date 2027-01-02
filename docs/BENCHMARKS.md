# Observed on-device latency (not a controlled benchmark)

This page records the on-device evidence collected for the **Gemma3-1B SRQ** NPU path
(`Gemma3-1B-IT_q8_srq_sm8635.litertlm`) on one Poco F6 (SM8635, Hexagon v73) running fork
beta.9 and beta.10. These are **observed UI timings and single compile reports**, not a
controlled benchmark. No repeated trials, token counts, tokens/s, memory profiles, thermal
profiles, or long-prompt measurements were recorded.

Related documents: [README](../README.md) | [F6_NPU.md](../F6_NPU.md) |
[DEVICE_NOTES](DEVICE_NOTES.md) | [TESTING](TESTING.md) | [DECISIONS](DECISIONS.md)

## Evidence sources (outside git)

The diagnostic reports and screenshots are local evidence kept outside the repository:

- `/storage/emulated/0/Download/gallery-f6-diagnostics-20261226-083923-npu-compile.txt`
  (beta.9, Gemma3-1B SRQ, NPU JIT compile).
- `/storage/emulated/0/Download/gallery-f6-diagnostics-20261227-182811-npu-compile.txt`
  (beta.10, Gemma3-1B SRQ, NPU cache hit).
- `/data/data/com.termux/files/home/npu-diag/app-screenshots/screenshot_1.jpg`
  (2026-12-27 18:30:51, beta.10 chat session).
- `/data/data/com.termux/files/home/npu-diag/app-screenshots/screenshot_2.jpg`
  (2026-12-26 08:42:29, beta.9 chat session).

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
  under `Downloads` and `npu-diag/`. Keep them as local evidence and do not add them to git.
- **Historical screenshots excluded.** Older Qwen3_1.7B screenshots from December 23/24 remain
  historical observations from unspecified builds and are not evidence for beta.9/beta.10 or for
  the Gemma3-1B path.
- **No stable-release claim.** The compile/chat evidence covers the primary Gemma3-1B SRQ path;
  Qwen3.5 SRQ remains experimental/secondary and unverified on device. A controlled benchmark and
  broader validation are still needed before any stable-release claim.

## Still needed for a controlled benchmark

Run the Gallery benchmark on the physical Poco F6 with a recorded build, firmware, and diagnostic
report, on both CPU and NPU, with fixed model settings and repeated trials. Record token counts,
prefill/decode timings, memory, thermals, and long-prompt behavior. Until then, only the observed
UI latencies above are recorded.
