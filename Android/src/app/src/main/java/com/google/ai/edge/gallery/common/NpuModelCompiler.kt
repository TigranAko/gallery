/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.common

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/**
 * On-device NPU JIT compilation for LiteRT-LM models.
 *
 * LiteRT-LM caches JIT-compiled Qualcomm NPU graphs in [cacheDir]. Chat initialization and this
 * compiler both use the same persistent directory, so a model compiled here loads from the cache
 * on the next chat start instead of recompiling. The compiler runs in an app-level coroutine so
 * closing the settings dialog does not abort a long compilation.
 */
object NpuModelCompiler {
  private const val TAG = "AGNpuModelCompiler"
  const val LITERTLM_VERSION = "0.21.0"
  const val NPU_RUNTIME_VERSION = "2.5.0"
  const val QNN_VERSION = "2.53.0"
  // Bumped when the compiler plugin behavior changes. Beta.8 and older compiled
  // DynamicUpdateSlice into the decode graph (corrupting the Gemma3 KV cache), so
  // their cache must not be reused by the DUS-rejecting plugin in beta.9+.
  const val CACHE_DIR_NAME = "npu_compile_cache_v2"
  private const val LEGACY_CACHE_DIR_NAME = "npu_compile_cache"
  private const val PROGRESS_INTERVAL_MS = 1500L
  private const val JOURNAL_INTERVAL_MS = 5000L
  private const val MIN_FREE_DISK_BYTES = 1L shl 30
  private const val MIN_FREE_RAM_BYTES = 512L shl 20
  private const val MAX_EVIDENCE_LINES = 160
  private val PLUGIN_APPLIED_COUNT =
    Regex("(\\d+) compiler plugins were applied successfully")
  private val COULD_NOT_CREATE_OP = Regex("could not create op:\\s*(\\S+)")
  private val NO_CONSTRUCTIBLE_OP =
    Regex("No constructible op for\\s+0x[0-9a-fA-F]+\\s+'([^']+)'")
  private val QNN_FINALIZE_STATUS =
    Regex("QnnGraph_finalize done\\. status (0x[0-9a-fA-F]+)")
  private val LOGCAT_PREFIX =
    Regex("^\\d{2}-\\d{2} \\d{2}:\\d{2}:\\d{2}\\.\\d+\\s+\\d+\\s+\\d+\\s+[VDIWEF]\\s+[^:]+:\\s*")

  /** A downloaded or imported model that can be compiled for the NPU. */
  data class CompileTarget(
    val key: String,
    val displayName: String,
    val path: String,
    val maxTokens: Int,
    val fileSizeBytes: Long,
    val acceleratorLabel: String,
    val supportsNpu: Boolean,
    val npuAddedByF6Override: Boolean = false,
  )

  sealed interface CompileState {
    data object Idle : CompileState

    data class Running(
      val targetName: String,
      val elapsedMs: Long,
      val cacheBytes: Long,
      val lastLog: String,
    ) : CompileState

    data class Finished(
      val targetName: String,
      val success: Boolean,
      val message: String,
      val elapsedMs: Long,
      val cacheBytes: Long,
      val reportName: String?,
    ) : CompileState
  }

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
  private val running = AtomicBoolean(false)
  private val _state = MutableStateFlow<CompileState>(CompileState.Idle)
  val state: StateFlow<CompileState> = _state.asStateFlow()

  /** Persistent, app-owned directory shared by NPU compilation and chat initialization. */
  fun cacheDir(context: Context): File =
    File(context.applicationContext.filesDir, CACHE_DIR_NAME).apply { mkdirs() }

  fun cacheSizeBytes(context: Context): Long = cacheFiles(cacheDir(context)).sumOf { it.length() }

  /**
   * Deletes the beta.8 and older NPU cache produced by the unpatched compiler plugin. That cache
   * contains a decode graph with a Gemma2-only DynamicUpdateSlice lowering that overwrites the
   * whole KV cache. Safe to call repeatedly; meant for a background thread.
   */
  fun cleanupLegacyCache(context: Context) {
    val legacy = File(context.applicationContext.filesDir, LEGACY_CACHE_DIR_NAME)
    if (!legacy.exists()) return
    val bytes = cacheFiles(legacy).sumOf { it.length() }
    if (legacy.deleteRecursively()) {
      Log.i(TAG, "Removed legacy NPU cache ${legacy.absolutePath} (${mb(bytes)} MB)")
    } else {
      Log.w(TAG, "Failed to remove legacy NPU cache ${legacy.absolutePath}")
    }
  }

  /** Starts compiling [target] on the NPU. Returns false if a compilation is already running. */
  fun start(context: Context, target: CompileTarget): Boolean {
    if (!running.compareAndSet(false, true)) return false
    val appContext = context.applicationContext
    scope.launch {
      var reportName: String? = null
      var success = false
      var message = "Compilation was cancelled."
      var elapsedMs = 0L
      var cacheBytes = 0L
      val startMs = System.currentTimeMillis()
      val signals = CompileLogSignals()
      var logMark = NpuDiagnostics.logcatMark(appContext)
      var journalLastMs = 0L
      try {
        val cache = cacheDir(appContext)
        val beforeFiles = cacheFiles(cache)
        cacheBytes = beforeFiles.sumOf { it.length() }
        // Keep the process foreground/unfrozen while the native compiler runs for minutes and
        // allocates several GB. Without this Android may freeze or LMK-kill the process while
        // serializing the compiled contexts.
        NpuCompileService.start(appContext, target.displayName)
        NpuDiagnostics.startCompileJournal(
          appContext,
          buildString {
            append("event=start ")
            append("version=${com.google.ai.edge.gallery.BuildConfig.VERSION_NAME} ")
            append("model=${target.displayName} path=${target.path} size=${target.fileSizeBytes} ")
            append("max_tokens=${target.maxTokens} cache=${cache.absolutePath} ")
            append("cache_bytes=$cacheBytes free_disk_mb=${mb(cache.usableSpace)} ")
            append(NpuDiagnostics.memorySnapshot(appContext))
          },
        )
        _state.value =
          CompileState.Running(
            targetName = target.displayName,
            elapsedMs = 0L,
            cacheBytes = cacheBytes,
            lastLog = "Initializing NPU engine…",
          )
        val outcome =
          coroutineScope {
            val work = async(Dispatchers.IO) {
              compileBlocking(appContext, target, cache, beforeFiles)
            }
            while (!work.isCompleted) {
              delay(PROGRESS_INTERVAL_MS)
              val (chunk, newMark) = NpuDiagnostics.logcatSince(appContext, logMark)
              if (chunk.isNotEmpty()) {
                signals.scan(chunk)
                for (line in importantLogLines(chunk)) {
                  NpuDiagnostics.appendCompileJournal(appContext, "event=log line=$line")
                }
              }
              logMark = newMark
              val elapsed = System.currentTimeMillis() - startMs
              val currentCacheBytes = cacheFiles(cache).sumOf { it.length() }
              val lastLog = lastCompileLog(appContext)
              _state.value =
                CompileState.Running(
                  targetName = target.displayName,
                  elapsedMs = elapsed,
                  cacheBytes = currentCacheBytes,
                  lastLog = lastLog,
                )
              val now = System.currentTimeMillis()
              if (now - journalLastMs >= JOURNAL_INTERVAL_MS) {
                journalLastMs = now
                NpuDiagnostics.appendCompileJournal(
                  appContext,
                  "event=heartbeat elapsed_ms=$elapsed cache_bytes=$currentCacheBytes " +
                    "signals=${signals.compact()} last=${clipLine(lastLog)} " +
                    NpuDiagnostics.memorySnapshot(appContext),
                )
              }
            }
            work.await()
          }
        // Give the asynchronous logcat capture a moment to flush the last native lines.
        delay(300)
        val (finalChunk, finalMark) = NpuDiagnostics.logcatSince(appContext, logMark)
        if (finalChunk.isNotEmpty()) signals.scan(finalChunk)
        logMark = finalMark
        val refined = refineOutcome(outcome, signals, cache, beforeFiles)
        Log.i(TAG, "NPU compile signals: ${signals.compact()}")
        success = refined.success
        message = refined.message
        elapsedMs = System.currentTimeMillis() - startMs
        cacheBytes = cacheFiles(cache).sumOf { it.length() }
        val extra =
          buildReportExtra(
            context = appContext,
            target = target,
            outcome = refined,
            elapsedMs = elapsedMs,
            cache = cache,
            cacheBytes = cacheBytes,
            freeDiskBytes = cache.usableSpace,
            signals = signals,
          )
        NpuDiagnostics.appendCompileJournal(
          appContext,
          "event=outcome success=$success elapsed_ms=$elapsedMs cache_bytes=$cacheBytes " +
            "signals=${signals.compact()} message=${clipLine(message)} " +
            NpuDiagnostics.memorySnapshot(appContext),
        )
        reportName =
          NpuDiagnostics.save(
            context = appContext,
            reason = if (success) "npu-compile" else "npu-compile-failed",
            extra = extra,
          )
      } catch (t: Throwable) {
        Log.e(TAG, "NPU compilation crashed", t)
        NpuDiagnostics.appendCompileJournal(
          appContext,
          "event=exception error=${t.javaClass.name}: ${t.message} " +
            NpuDiagnostics.memorySnapshot(appContext),
        )
        message = "Compilation failed: ${t.javaClass.simpleName}: ${t.message}"
        elapsedMs = System.currentTimeMillis() - startMs
        try {
          val cache = cacheDir(appContext)
          cacheBytes = cacheFiles(cache).sumOf { it.length() }
          reportName =
            NpuDiagnostics.save(
              context = appContext,
              reason = "npu-compile-failed",
              extra =
                buildString {
                  appendLine("== NPU compile crash ==")
                  appendLine("model=${target.displayName} path=${target.path}")
                  appendLine("elapsed_ms=$elapsedMs")
                  appendLine("error=$t")
                  appendLine(signals.summary())
                },
            )
        } catch (_: Throwable) {}
      } finally {
        // Always terminate the journal with event=finished so the next launch knows this compile
        // ended cleanly and does not treat the session as a crash.
        NpuDiagnostics.appendCompileJournal(
          appContext,
          "event=finished success=$success elapsed_ms=$elapsedMs cache_bytes=$cacheBytes " +
            "report=$reportName message=${clipLine(message)} " +
            NpuDiagnostics.memorySnapshot(appContext),
        )
        _state.value =
          CompileState.Finished(
            targetName = target.displayName,
            success = success,
            message = message,
            elapsedMs = elapsedMs,
            cacheBytes = cacheBytes,
            reportName = reportName,
          )
        NpuCompileService.stop(appContext)
        running.set(false)
      }
    }
    return true
  }

  private data class CompileOutcome(val success: Boolean, val message: String, val detail: String = "")

  /**
   * Monotonic evidence extracted from the app's own logcat while the NPU engine initializes.
   * LiteRT's "engine initialized" return value alone is not proof of NPU usage: when the compiler
   * plugin directory is missing, LiteRT logs "No compiler library dir set" and silently runs the
   * model on the CPU.
   */
  private class CompileLogSignals {
    var noCompilerDir = false
      private set
    var pluginAttempted = false
      private set
    var pluginLoaded = false
      private set
    var pluginsApplied = 0
      private set
    var qnnContexts = 0
      private set
    var serializedContextBins = 0
      private set
    var jitReserialized = false
      private set
    var cachedModelHit = false
      private set
    var prefillDetected = false
      private set
    var npuAcceleratorMissing = 0
      private set
    var pluginFailed = false
      private set
    var qnnFinalizeFailure = ""
      private set
    val failedOps = LinkedHashSet<String>()
    private val evidence = ArrayList<String>()
    private val seenEvidence = HashSet<String>()

    fun scan(log: String) {
      for (raw in log.lineSequence()) {
        val line = normalize(raw)
        if (line.isEmpty()) continue
        val lower = line.lowercase()
        if (lower.contains("no compiler library dir set")) {
          noCompilerDir = true
          addEvidence(line)
        }
        if (lower.contains("attempting to load plugin at")) {
          pluginAttempted = true
          addEvidence(line)
        }
        if (lower.contains("loaded plugin at")) {
          pluginLoaded = true
          addEvidence(line)
        }
        if (lower.contains("compiler plugins were applied successfully")) {
          val count =
            PLUGIN_APPLIED_COUNT.find(line)?.groupValues?.getOrNull(1)?.toIntOrNull() ?: 0
          if (count > pluginsApplied) pluginsApplied = count
          if (count == 0) pluginFailed = true
          addEvidence(line)
        }
        if (lower.contains("plugin errs:") || lower.contains("a compiler plugin failed")) {
          pluginFailed = true
          addEvidence(line)
        }
        if (line.contains("No constructible op for")) {
          NO_CONSTRUCTIBLE_OP.find(line)?.groupValues?.getOrNull(1)?.let { failedOps.add(it) }
          addEvidence(line)
        }
        if (line.contains("could not create op:")) {
          COULD_NOT_CREATE_OP.find(line)?.groupValues?.getOrNull(1)?.let { failedOps.add(it) }
          addEvidence(line)
        }
        if (line.contains("QnnGraph_finalize done. status")) {
          val status = QNN_FINALIZE_STATUS.find(line)?.groupValues?.getOrNull(1).orEmpty()
          if (status.isNotEmpty() && status != "0x0") {
            qnnFinalizeFailure = status
            addEvidence(line)
          }
        }
        if (line.contains("Creating new QNN context")) {
          qnnContexts += 1
          addEvidence(line)
        }
        if (line.contains("Serialized a context bin")) {
          serializedContextBins += 1
          addEvidence(line)
        }
        if (line.contains("JIT compilation changed model")) {
          jitReserialized = true
          addEvidence(line)
        }
        if (line.contains("Flatbuffer model initialized from cached model")) {
          cachedModelHit = true
          addEvidence(line)
        }
        if (line.contains("Detected NPU prefill size")) {
          prefillDetected = true
          addEvidence(line)
        }
        if (line.contains("NPU accelerator could not be loaded")) {
          npuAcceleratorMissing += 1
          addEvidence(line)
        }
        if (
          lower.contains("qnn op validation failed") ||
            lower.contains("is not supported in qualcomm compiler") ||
            lower.contains("plugin errs:")
        ) {
          addEvidence(line)
        }
      }
    }

    fun compact(): String =
      "noCompilerDir=$noCompilerDir pluginAttempted=$pluginAttempted " +
        "pluginLoaded=$pluginLoaded pluginFailed=$pluginFailed pluginsApplied=$pluginsApplied " +
        "failedOps=${failedOps.size} qnnFinalize=${qnnFinalizeFailure.ifEmpty { "none" }} " +
        "qnnContexts=$qnnContexts contextBins=$serializedContextBins " +
        "jitReserialized=$jitReserialized cachedModelHit=$cachedModelHit " +
        "prefillDetected=$prefillDetected npuEnvMisses=$npuAcceleratorMissing"

    fun summary(): String =
      buildString {
        appendLine("== NPU log signals ==")
        appendLine("no_compiler_library_dir_set=$noCompilerDir")
        appendLine("plugin_load_attempted=$pluginAttempted plugin_loaded=$pluginLoaded")
        appendLine(
          "compiler_plugin_failed=$pluginFailed failed_ops=" +
            failedOps.joinToString(prefix = "[", postfix = "]")
        )
        appendLine("qnn_finalize_failure=" + qnnFinalizeFailure.ifEmpty { "none" })
        appendLine("compiler_plugins_applied=$pluginsApplied")
        appendLine(
          "qnn_contexts_created=$qnnContexts serialized_context_bins=$serializedContextBins"
        )
        appendLine(
          "jit_model_reserialized=$jitReserialized cached_model_hit=$cachedModelHit"
        )
        appendLine(
          "npu_prefill_detected=$prefillDetected npu_accelerator_missing_events=$npuAcceleratorMissing"
        )
        appendLine("evidence_lines=${evidence.size}")
        for (line in evidence) {
          appendLine("log=$line")
        }
      }

    private fun normalize(raw: String): String {
      val trimmed = raw.trim()
      if (trimmed.isEmpty()) return ""
      return LOGCAT_PREFIX.replaceFirst(trimmed, "")
    }

    private fun addEvidence(line: String) {
      if (evidence.size >= MAX_EVIDENCE_LINES) return
      val clipped = if (line.length > 260) line.take(259) + "…" else line
      if (seenEvidence.add(clipped)) evidence.add(clipped)
    }
  }

  private fun refineOutcome(
    outcome: CompileOutcome,
    signals: CompileLogSignals,
    cache: File,
    beforeFiles: List<File>,
  ): CompileOutcome {
    if (!outcome.success) return outcome
    val afterFiles = cacheFiles(cache)
    val newFiles =
      afterFiles.filter { f -> beforeFiles.none { it.absolutePath == f.absolutePath } }
    val newCacheBytes = newFiles.sumOf { it.length() }
    val jitRan =
      signals.pluginsApplied > 0 ||
        signals.serializedContextBins > 0 ||
        signals.jitReserialized ||
        signals.qnnContexts > 0
    val qnnLoaded = signals.qnnContexts > 0
    if (
      signals.noCompilerDir &&
        signals.pluginsApplied == 0 &&
        !qnnLoaded &&
        !signals.cachedModelHit
    ) {
      return CompileOutcome(
        false,
        "NPU compiler plugin was not invoked: LiteRT reported 'No compiler library dir set', " +
          "so the model was not JIT-compiled for the NPU and would run on the CPU.",
      )
    }
    if (
      !signals.cachedModelHit &&
        signals.pluginsApplied == 0 &&
        !qnnLoaded &&
        (signals.pluginFailed || signals.npuAcceleratorMissing > 0)
    ) {
      val details = buildList {
        if (signals.failedOps.isNotEmpty()) {
          add("failed op: " + signals.failedOps.take(3).joinToString(", "))
        }
        if (signals.qnnFinalizeFailure.isNotEmpty()) {
          add("QnnGraph_finalize status " + signals.qnnFinalizeFailure)
        }
      }
      val suffix = if (details.isEmpty()) "" else " (" + details.joinToString("; ") + ")"
      return CompileOutcome(
        false,
        "NPU compiler plugin failed$suffix; LiteRT fell back to the CPU without creating " +
          "QNN contexts or cache files.",
      )
    }
    if (
      signals.pluginAttempted &&
        signals.pluginsApplied == 0 &&
        !qnnLoaded &&
        !signals.cachedModelHit
    ) {
      return CompileOutcome(
        false,
        "NPU compiler plugin loaded but applied 0 plugins, so the model would run on the CPU.",
      )
    }
    val message =
      when {
        signals.cachedModelHit && newFiles.isEmpty() ->
          "NPU cache hit: LiteRT loaded the compiled model without recompiling."
        signals.cachedModelHit ->
          "NPU cache loaded; ${newFiles.size} new cache file(s), ${mb(newCacheBytes)} MB."
        signals.pluginsApplied > 0 && qnnLoaded ->
          "NPU JIT compilation finished: ${signals.pluginsApplied} compiler plugin(s), " +
            "${signals.qnnContexts} QNN context(s), ${signals.serializedContextBins} context " +
            "binary(ies). Cache: ${afterFiles.size} file(s), " +
            "${mb(afterFiles.sumOf { it.length() })} MB " +
            "(${newFiles.size} new, ${mb(newCacheBytes)} MB)."
        signals.pluginsApplied > 0 ->
          "NPU JIT compilation ran (${signals.pluginsApplied} compiler plugin(s), " +
            "${signals.serializedContextBins} context binary(ies)), but LiteRT did not create " +
            "QNN contexts or cache files."
        jitRan ->
          "NPU engine initialized with ${signals.qnnContexts} QNN context(s) " +
            "(${signals.serializedContextBins} serialized, ${newFiles.size} new cache file(s))."
        newFiles.isNotEmpty() ->
          "NPU engine initialized and wrote ${newFiles.size} cache file(s), ${mb(newCacheBytes)} MB."
        else ->
          "NPU engine initialized, but neither NPU compilation signals nor cache files were " +
            "observed. Check the diagnostics report."
      }
    return CompileOutcome(true, message, outcome.detail)
  }

  @OptIn(ExperimentalApi::class)
  private fun compileBlocking(
    context: Context,
    target: CompileTarget,
    cache: File,
    beforeFiles: List<File>,
  ): CompileOutcome {
    val modelFile = File(target.path)
    if (!modelFile.isFile) {
      return CompileOutcome(false, "Model file not found: ${target.path}")
    }
    val nativeDir = context.applicationInfo.nativeLibraryDir
    val requiredLibs =
      listOf(
        "libLiteRtCompilerPlugin_Qualcomm.so",
        "libLiteRtDispatch_Qualcomm.so",
        "libQnnHtp.so",
        "libQnnHtpPrepare.so",
        "libQnnHtpV73Skel.so",
        "libQnnSystem.so",
        "libf6npu_patch.so",
      )
    val missingLibs = requiredLibs.filter { !File(nativeDir, it).isFile }
    if (missingLibs.isNotEmpty()) {
      return CompileOutcome(false, "APK is missing NPU libraries: ${missingLibs.joinToString()}")
    }
    val freeDisk = cache.usableSpace
    val requiredDisk = maxOf(MIN_FREE_DISK_BYTES, modelFile.length() * 2)
    if (freeDisk in 1 until requiredDisk) {
      return CompileOutcome(
        false,
        "Not enough free storage: ${mb(freeDisk)} MB available, ${mb(requiredDisk)} MB required",
      )
    }
    val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
    val memoryInfo = ActivityManager.MemoryInfo()
    activityManager.getMemoryInfo(memoryInfo)
    if (memoryInfo.availMem < MIN_FREE_RAM_BYTES) {
      return CompileOutcome(
        false,
        "Not enough free RAM (${mb(memoryInfo.availMem)} MB). Close other apps and retry.",
      )
    }

    if (F6NpuPatch.isTargetDevice && !F6NpuPatch.ensureLoaded()) {
      return CompileOutcome(
        false,
        "Failed to load libf6npu_patch.so (SM8635 FP16 capability patch)",
      )
    }
    NpuDiagnostics.appendCompileJournal(
      context,
      "event=engine_init_start patch=${F6NpuPatch.status()} " +
        NpuDiagnostics.memorySnapshot(context),
    )
    val startNs = System.nanoTime()
    var initialized = false
    var failure: Throwable? = null
    val engine =
      Engine(
        EngineConfig(
          modelPath = target.path,
          backend = Backend.NPU(nativeLibraryDir = nativeDir),
          maxNumTokens = target.maxTokens,
          cacheDir = cache.absolutePath,
        )
      )
    try {
      ExperimentalFlags.enableBenchmark = false
      ExperimentalFlags.enableSpeculativeDecoding = false
      engine.initialize()
      initialized = true
      NpuDiagnostics.appendCompileJournal(
        context,
        "event=engine_initialized elapsed_ms=${(System.nanoTime() - startNs) / 1_000_000} " +
          NpuDiagnostics.memorySnapshot(context),
      )
    } catch (t: Throwable) {
      failure = t
      Log.e(TAG, "NPU compilation failed for ${target.displayName}", t)
      NpuDiagnostics.appendCompileJournal(
        context,
        "event=engine_failed error=${t.javaClass.name}: ${t.message} " +
          NpuDiagnostics.memorySnapshot(context),
      )
    } finally {
      NpuDiagnostics.appendCompileJournal(
        context,
        "event=engine_close_start elapsed_ms=${(System.nanoTime() - startNs) / 1_000_000} " +
          NpuDiagnostics.memorySnapshot(context),
      )
      try {
        engine.close()
      } catch (_: Throwable) {}
      ExperimentalFlags.enableBenchmark = false
      ExperimentalFlags.enableSpeculativeDecoding = false
      NpuDiagnostics.appendCompileJournal(
        context,
        "event=engine_closed elapsed_ms=${(System.nanoTime() - startNs) / 1_000_000} " +
          NpuDiagnostics.memorySnapshot(context),
      )
    }
    val elapsedMs = (System.nanoTime() - startNs) / 1_000_000
    val afterFiles = cacheFiles(cache)
    val newFiles = afterFiles.filter { f -> beforeFiles.none { it.absolutePath == f.absolutePath } }
    if (failure != null || !initialized) {
      val t = failure
      return CompileOutcome(
        false,
        "NPU compilation failed: ${t?.javaClass?.simpleName ?: "Unknown error"}: ${t?.message ?: ""}",
        "stacktrace=$t\nelapsed_engine_ms=$elapsedMs\nnew_cache_files=${newFiles.size}",
      )
    }
    NpuDiagnostics.appendCompileJournal(
      context,
      "event=cache_scanned files=${afterFiles.size} new=${newFiles.size} " +
        "bytes=${afterFiles.sumOf { it.length() }} " +
        NpuDiagnostics.memorySnapshot(context),
    )
    val detail =
      buildString {
        appendLine("elapsed_engine_ms=$elapsedMs")
        appendLine("new_cache_files=${newFiles.size}")
        appendLine("cache_files_total=${afterFiles.size}")
        for (file in afterFiles.take(50)) {
          appendLine("cache_file=${file.absolutePath} size=${file.length()} mtime=${file.lastModified()}")
        }
      }
    val message =
      if (afterFiles.isEmpty()) {
        "NPU engine initialized, but no cache files were written to ${cache.absolutePath}."
      } else {
        "NPU compilation finished. Cache: ${afterFiles.size} file(s), ${mb(cacheFiles(cache).sumOf { it.length() })} MB."
      }
    return CompileOutcome(true, message, detail)
  }

  private fun buildReportExtra(
    context: Context,
    target: CompileTarget,
    outcome: CompileOutcome,
    elapsedMs: Long,
    cache: File,
    cacheBytes: Long,
    freeDiskBytes: Long,
    signals: CompileLogSignals,
  ): String =
    buildString {
      appendLine("== NPU compile ==")
      appendLine("runtime=LiteRT-LM $LITERTLM_VERSION, LiteRT NPU $NPU_RUNTIME_VERSION, QNN $QNN_VERSION")
      appendLine("soc=${Build.SOC_MODEL} hardware=${Build.HARDWARE} abis=${Build.SUPPORTED_ABIS.joinToString(",")}")
      appendLine("f6_patch=${F6NpuPatch.status()}")
      appendLine("target_name=${target.displayName}")
      appendLine("target_path=${target.path}")
      appendLine("target_size_bytes=${target.fileSizeBytes}")
      appendLine("max_tokens=${target.maxTokens}")
      appendLine("accelerators=${target.acceleratorLabel} supports_npu=${target.supportsNpu}")
      appendLine("nativeLibraryDir=${context.applicationInfo.nativeLibraryDir}")
      appendLine("cacheDir=${cache.absolutePath}")
      appendLine("cache_bytes=$cacheBytes")
      appendLine("free_disk_mb=${mb(freeDiskBytes)}")
      appendLine("elapsed_ms=$elapsedMs")
      appendLine("success=${outcome.success}")
      appendLine("message=${outcome.message}")
      if (outcome.detail.isNotBlank()) {
        appendLine(outcome.detail.trimEnd())
      }
      append(signals.summary())
    }

  private val IMPORTANT_LOG_MARKERS =
    listOf(
      "Creating new QNN context",
      "QnnContext_getBinary done",
      "Serialized a context bin",
      "Starting QNN compilation",
      "JIT compilation changed model",
      "Flatbuffer model initialized from cached",
    )

  /** Picks durable stage-transition lines from a logcat chunk for the compile journal. */
  private fun importantLogLines(chunk: String): List<String> {
    val result = ArrayList<String>()
    for (raw in chunk.lineSequence()) {
      val trimmed = raw.trim()
      if (trimmed.isEmpty()) continue
      if (IMPORTANT_LOG_MARKERS.any { trimmed.contains(it) }) {
        val normalized = LOGCAT_PREFIX.replaceFirst(trimmed, "")
        result.add(clipLine(normalized, 420))
      }
    }
    return result.takeLast(8)
  }

  private fun clipLine(line: String, max: Int = 260): String =
    if (line.length > max) line.take(max - 1) + "…" else line

  private fun lastCompileLog(context: Context): String {
    val tail = NpuDiagnostics.recentLogcat(context, maxBytes = 16384)
    if (tail.isBlank()) return "Waiting for logcat output…"
    val keywords =
      listOf(
        "qnn",
        "partition",
        "compil",
        "subgraph",
        "graph",
        "delegat",
        "HTP",
        "NPU",
        "Prepare",
        "compiler plugin",
        "context binary",
        "context bin",
        "compiler library dir",
        "JIT compilation changed",
      )
    val lines =
      tail.lineSequence()
        .map { it.trim() }
        .filter { it.isNotEmpty() }
        .filter { line -> keywords.any { line.contains(it, ignoreCase = true) } }
        .toList()
    val line = lines.lastOrNull() ?: tail.lineSequence().lastOrNull { it.isNotBlank() }?.trim() ?: ""
    return if (line.length > 180) "…" + line.takeLast(179) else line
  }

  private fun cacheFiles(dir: File): List<File> {
    if (!dir.isDirectory) return emptyList()
    return try {
      dir
        .walkTopDown()
        .onEnter { it == dir || !it.name.startsWith(".") }
        .filter { it.isFile && it.length() > 0 }
        .sortedBy { it.absolutePath }
        .toList()
    } catch (_: Throwable) {
      emptyList()
    }
  }

  private fun mb(bytes: Long): Long = (bytes + 1024 * 1024 - 1) / (1024 * 1024)
}
