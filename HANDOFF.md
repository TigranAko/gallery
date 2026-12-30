# HANDOFF: Qwen3.5-4B на Hexagon V73 NPU в gallery_f6

Эта сессия завершена вынужденно: контекст переполнен, предыдущий агент зациклился на
отладке Qwen3-1.7B и карте памяти. Новый чат должен начать с этого файла и `git log`.

## Главная цель

Довести **Qwen3.5-4B `.litertlm` на NPU** в форке `TigranAko/gallery` (проект в этой
папке, ветка `f6-npu`) на Poco F6 (SM8635 / Hexagon V73, 4 МБ VTCM, Android 16, 12 ГБ).
Приоритет: сначала стабильная компиляция и NPU-чат Qwen3.5-4B. Не ломать уже рабочий
NPU-стек устройства и Gemma3-1B SRQ. Решение должно быть общим для `.litertlm`, а не
хаком под одну модель.

## Обязательные правила работы

- **Использовать субагентов эффективно.** Независимые исследования (чтение логов, анализ
  исходников LiteRT/QNN, разбор модели, проверка старых отчётов) запускать параллельно
  через subagent (`explore`/`general`), а в основной контекст забирать только выводы.
  Не складывать в основной контекст килобайты логов.
- Отвечать пользователю **на русском**, кратко и по делу.
- Никакого adb/root: проверка на устройстве только через отчёты/логи приложения в
  `Downloads` и локальный запуск в Termux.
- **Термобезопасность (обязательно).** Любой тяжёлый запуск NPU/QNN (`run_gen.py`,
  `probe_run.py`, компиляция) — только в foreground через
  `python3 scripts/guard_npu_run.py --timeout <120..300> --log <file> -- <cmd>`,
  без `background:true` и без собственного долгого `timeout`. Guard откажется стартовать,
  пока телефон горячий (`battery>37.5C`, `cpu_therm>46C`, `cpuss/nsp/gpu>55C`), и убьёт
  всю process group при `battery>=39.5C`, `cpu_therm>=53C`, `cpuss>=64C`, `nsp/gpu>=61C`,
  `cpu>=70C`, `MemAvailable<1500MB`, логе >150MB или по таймауту. Даже с guard не
  запускать компиляции подряд: после каждого запуска ждать остывания (guard сам вернёт
  код 125, пока не остынет). Нарушение этого правила 30.12 перегрело телефон и привело
  к перезагрузке.
- Сборка APK — только через GitHub Actions. Стабильный релиз — только после проверки
  компиляции, NPU-чата и бенчмарка на устройстве.
- В репозитории gallery не должно быть упоминаний внешнего отдельного проекта
  (`llama.cpp`, `start_npu.sh`, `llama-server`, `HTP0` и т.п.). Не запускать тяжёлый
  QNN-компил одновременно с ним.
- Использовать только SM8635 (V73). Не подсовывать модели/библиотеки под SM8550/SM8650.
- Код, скрипты и документацию держать в git. Тяжёлые логи и тестовые рантаймы лежат
  **вне git**: `/data/data/com.termux/files/home/npu-diag/`.
- Пользователь считает текущий объём изменений относительно upstream избыточным:
  не наращивать патчи вслепую. Для каждого изменения фиксировать минимальность и
  проверять, нельзя ли решить проще (сначала Maven-плагин/опции QNN, потом минимальный
  набор source-патчей).

## Текущее состояние репозитория

- База: upstream `1.0.23`; ветка `f6-npu` (default), `main` — зеркало upstream.
- HEAD на момент handoff: `8fc1df57` («qnn: avoid copying split FC weights and allow
  32768-channel chunks») + этот `HANDOFF.md`.
- В upstream 1.0.23 **нет Qualcomm NPU-стека компиляции**: только enum `Accelerator.NPU`
  и UI-упоминания. Весь стек добавлен форком:
  - LiteRT-LM 0.21.0 + `litert-npu-runtime-qualcomm` 2.5.0 + QNN 2.53.0;
  - `libf6npu_patch.so` (FP16 capability byte в `libQnnHtpPrepare.so`, crash-хендлеры,
    патч `invocation_context_set_options`, shim dispatch options);
  - компиляция моделей вынесена в боковое меню (beta.10);
  - диагностика без adb (in-app logcat + отчёт в `Downloads`).
- Beta.10 (versionCode 60) собрана в CI, но в GitHub Releases не публиковалась; последний
  pre-release — beta.9 (`6f38ca61`). Документация beta.10 закоммичена (`97e3d856`).
- `.github/workflows/build_android.yaml` **всё ещё использует Maven-плагин** (969 880 б)
  + `patch_f6_qnn_plugin.py`. Source-built плагин в APK ещё не интегрирован.
- `.github/workflows/build_qnn_plugin.yaml` собирает source-built плагин из LiteRT
  `v2.5.0` (commit `e12b78b3...`), артефакт `qnn-compiler-plugin`
  (`libLiteRtCompilerPlugin_Qualcomm.so` + `libLiteRt.so`).
- `scripts/verify_f6_apk.py`, `README.md`, `F6_NPU.md` — обновлять при изменениях.

## Что уже проверено и где тупики

1. **Maven-плагин (beta.10)** компилирует Gemma3-1B, но на Qwen:
   - Qwen3-1.7B падает на `q::QNN_RmsNorm` (`0x3ea`);
   - Qwen3.5-4B: `qnn_partition_0` finalized `0x0`, `qnn_partition_1` падает на
     `q::flat_from_vtcm` (`0x3ea`) в `ElementWiseMultiply_146628`; до этого были
     `q::Concat` 32 МБ `[1,32,1024,128]` и 16 МБ `[1,32,16,4096]`, `q::Mul
     [1024,16,2,128]` (8192 sub-ops), `q::ConvLayer.fpmatmul` (9216 sub-ops).
   - Qwen3.5-2B: 25 703 ops в SG0, много concat (1175 двухвходовых, 36×16-входовых,
     20×4-входовых), оси 2/3/1, F32-weight FC `[32,2560]`.
2. **Source-built плагин v2.5.0** (патчи в `scripts/`):
   - `dynamic_update_slice_op_builder.cc` (DUS→Scatter/copy);
   - `scripts/fully_connected_op_builder.cc`: INT16 a16w8 FC вместо FP16/HMX
     (FP16/HMX на V73 даёт all-zero!), плюс разбиение FC с `N > 32768` на сбалансированные
     чанки по 32768 с `QNN_OP_CONCAT` и `CreateStaticTensorWithSuffix(..., copy_data=false)`;
   - `scripts/patch_transpose_concat.py` (`LowerDuplicateConcat` →
     `LowerConcatToMatMulAdd` → `CommuteTransposeOverConcat`);
   - другие общие патчи из workflow (`kRmsNorm`→`odml.rms_norx`, Select, CumSum и т.д.).
   - Source-built плагин имеет `DT_NEEDED: libLiteRt.so`, требует ~52
     `LrtQualcommOptions*` из source-built `libLiteRt.so` — в APK их надо класть парой.
3. **QNN HTP особенности V73:**
   - per-channel INT16 FC с `N > 32768` ломается (`q::NullRequant`, all-zero или
     `std::bad_alloc`); при `N ≤ 32768` корректен;
   - >~54 уникальных QNN-контекстов / нехватка DSP-памяти → `qnn_partition_27` DMA 1003
     или `Error 6020`;
   - при `max_num_tokens=2048` QNN TCM migration даёт `q::*InputSlice ... Requires
     8388608 bytes` (VTCM tile 8 МБ > 4 МБ). При 1024 таких ошибок нет. `vtcm4` обязателен;
   - `QNN_FINALIZE_MULTI` в `libqnn_soc_preload.so` применяет prepare-опции
     (`const_prop_parallel_threads`, `const_prop_temp_gc_mb` и др.).
4. **Qwen3-1.7B: причина падения graph 257 — исчерпание `vm.max_map_count` (~65530),
   а не RAM.** В `npu-diag/logs/qwen17_mtrace6.log` при `malloc(16640)` `maps=65951`.
   Уточнённая причина (новое, важно):
   - в `/proc/self/maps` десятки тысяч пар `---p` (8 КБ guard) + `rw-p` ~20 КБ с именем
     `[anon:scudo:secondary]`;
   - простой однопоточный тест `npu-diag/mtest6` на 100k malloc(16640) даёт только
     primary-регионы (нет роста maps), а многопоточный `npu-diag/mtest8` (alloc в
     worker-потоке) даёт тысячи secondary-маппингов;
   - значит виноват не размер тензоров, а аллокации из **worker-потока**
     `const_prop` (Scudo secondary = отдельный mmap на аллокацию). Опция
     `const_prop_parallel_threads=1` всё равно создаёт пул из 1 потока.
   - **Следующий шаг, который надо проверить первым:** `const_prop_parallel_threads=0`
     (должен отключить пул и считать const_prop в основном потоке). Запуск делался, но
     лог `npu-diag/logs/qwen17_cp0.log` не успел появиться/был остановлен. Если поможет —
     это универсальный фикс для больших графов (и для Qwen3.5-4B), его можно передавать
     через dispatch/finalize-опции в APK.
   - Альтернативы, если опции нет/не работает: уменьшить размер графа/число аллокаций,
     разбиение на партиции, отказ от лишних split-патчей, либо interpose/иной аллокатор
     (в APK это сложно без LD_PRELOAD).
5. **Qwen3-1.7B никогда не имел успешной NPU-компиляции в gallery** (по старым отчётам
   `Downloads` модель не содержит QNN-контекстов; пользователь помнит другой проект).
   Не тратить на это время, но и не спорить.
6. **Модели** лежат в `/storage/emulated/0/Documents/llms/`:
   `Qwen3_1.7B.litertlm`, `Qwen3.5-2B_int8.litertlm`, `Qwen3.5-4B_int8.litertlm`.
   Также есть копии/тесты в `/data/data/com.termux/files/home/llms/` (проверить `ls`).

## Тестовое окружение в Termux

- Тестовый рантайм с плагином `8fc1df57` (INT16 + split, copy_data=false):
  `/data/data/com.termux/files/home/npu-diag/npu-runtime/runtime-test-int16-nocopy/`
  (в нём `libLiteRtCompilerPlugin_Qualcomm.so`, `libLiteRt.so`, `libQnnHtp*`,
  `libQnnHtpPrepare.so`, `libLiteRtDispatch_Qualcomm.so`).
- Запуск генерации:
  `cd /data/data/com.termux/files/home/npu-diag && env LD_LIBRARY_PATH=<rt>
  ADSP_LIBRARY_PATH=<rt> LD_PRELOAD=$PWD/libqnn_soc_preload.so MAX_NUM_TOKENS=128
  python3 run_gen.py /storage/emulated/0/Documents/llms/<model>.litertlm npu <rt>
  "prompt" 32`
  (проверить точные параметры `run_gen.py`/`run_q17_*.sh`; `MAX_NUM_TOKENS` — длина KV).
- Кэш компиляции: `LITERT_CACHE_DIR=<свежая папка>` (обязательно чистить между тестами,
  иначе используется старый скомпилированный контекст).
- Probe-тесты: `probe_run.py probe_ops/<x>.tflite <rt> <cache> --lib <rt>/libLiteRt.so
  --dims ... --odims ...`; CPU-эталон — с дефолтной `py018/litert_lm/liblitert-lm.so`.
- В `npu-diag/logs/` уже есть логи прошлых прогонов Qwen17/Qwen3.5-4B/2B, отчёты из
  `Downloads`, pydump-дампы, трассировщики аллокаций (`libmalloc_trace*.so`) и скрипты
  запуска. `npu-diag` в git gallery не входит.
- `/tmp` недоступен; `/data/data/com.termux/files/usr/tmp/opencode` периодически чистится —
  постоянные файлы держать в `npu-diag/`.

## План для нового чата (сначала Qwen3.5-4B, параллельно субагентами)

1. Прочитать `HANDOFF.md`, `README.md`, `F6_NPU.md`, `git log --oneline -15`,
   `.github/workflows/build_android.yaml`, `.github/workflows/build_qnn_plugin.yaml`.
2. Субагентом (explore) собрать из `npu-diag/logs/` и `Downloads` все отчёты именно по
   **Qwen3.5-4B** (`Qwen3.5-4B_int8.litertlm`): последние ошибки компиляции Maven-плагина
   и source-built плагина, список failing ops/types/shapes, какие op-билдеры отсутствуют.
3. Субагентом (explore/general) разобрать структуру `.litertlm` Qwen3.5-4B: сабграфы,
   типы op (особенно `flat_from_vtcm`, `Concat`, `ElementWiseMultiply`/`Mul`, F32-weight FC,
   attention/rope/quantize), размеры и число ops на сабграф.
4. Проверить `const_prop_parallel_threads=0` на Qwen3-1.7B (если ещё актуально) и сразу
   применить вывод к графам Qwen3.5-4B. Затем запустить Qwen3.5-4B на
   `runtime-test-int16-nocopy` с `MAX_NUM_TOKENS=128`, свежий кэш, и разобрать первую
   реальную ошибку finalize.
5. Двигаться к Qwen3.5-4B по одному блокеру за раз, начиная с самых дешёвых/общих
   исправлений (QNN-опции, партиционирование, минимальные lowering'и). Не добавлять
   патчи, пока не подтверждено, что Maven-плагин + опции не решают задачу проще.
6. После успешной компиляции/запуска Qwen3.5-4B на NPU:
   - проверить качество ответа/выход, подобрать INT16 FC scales при необходимости;
   - прогнать 128/512/1024 и бенчмарк;
   - проверить Gemma3-1B SRQ;
   - интегрировать проверенные изменения в APK workflow, поднять versionCode (beta.11),
     обновить `verify_f6_apk.py`, `README.md`, `F6_NPU.md`, собрать APK в CI.
7. Если потребуется менять `HANDOFF.md` — обновлять его по ходу, чтобы не терять контекст.

## Известные технические детали, которые не надо переоткрывать

- `QNN_FINALIZE_MULTI` строка: `const_prop_parallel_threads=1,const_prop_temp_gc_mb=64`
  применяется (в логе `const_prop thread pool created with threads: 1`).
  `memory_alloc_limit` — init graph option, через `QNN_FINALIZE_MULTI` игнорируется
  (остаётся 3584 МБ).
- `enable_const_memgroups=1` в verbose сначала печатается как init option=1, затем в
  options.cc `=0`; эффект не подтверждён.
- `QNN_FINALIZE_KEY=python_out QNN_FINALIZE_TYPE=1544 QNN_FINALIZE_STR=/abs/path` —
  единственный рабочий способ pydump (multi не пишет дамп).
- `QNN_VTCM_MB` — отдельный env preload для device/graph VTCM; `vtcm_size_for_tiling=8`
  не решение (8 МБ > 4 МБ).
- Никаких `aligned_alloc`/`posix_memalign`/`calloc`-всплесков в Qwen17 не было
  (trace11: malloc ~874k, calloc 1604, memalign 0, posix 7) — весь всплеск даёт malloc
  из worker-потока const_prop, уходящий в Scudo secondary.
- `libLiteRtDispatch_Qualcomm.so` в `runtime-test-fafee-optkey` — стоковый, не пропатчен
  `libf6npu_patch.so`; в `runtime-test-int16-nocopy` плагин/`libLiteRt.so` от `8fc1df57`.
- Source-built плагин с `copy_data=false` всё равно копирует веса при
  `QnnTensor_createGraphTensor`, но это не главная причина падения (главная — maps).
- Противоречие с пользователем про «Qwen3-1.7B работал на NPU раньше»: не спорить,
  считать целью текущие модели; Qwen3.5-4B — приоритет.
- Reproducer Qwen3.5-4B tiling: `npu-diag/probe_ops/pattern_mulsum.tflite`
  (Reshape -> Concat(dup) -> Reshape -> Mul(self) -> Sum axis=3). Без опций:
  `Tiling of op ... (q::Add)` и `(q::Mul)` по 8192 sub-ops, tile `[1,8,2,32]`,
  `in_runlist=79311`, 37632 vec, ~24 с. С `QNN_FINALIZE_MULTI=central_tiler_min_tiling=1`:
  0 tiling-предупреждений, `in_runlist=8851`, 1898 vec, ~8 с, вывод верный.
- На Qwen3-1.7B `central_tiler_min_tiling=1` убирает `std::bad_alloc` в graph_prepare
  stage 1 (компиляция 48 с), но вылезает следующий блокер: `q::flat_from_vtcm`
  (`graph_prepare failed 12`) → движок откатывается на CPU.
- Полный прогон Qwen3.5-4B с `central_tiler_min_tiling=1` был прерван из-за перегрева
  телефона (см. термобезопасность); результат prepare ещё не получен.
- `scripts/guard_npu_run.py` — обязательный watchdog для всех тяжёлых запусков.
