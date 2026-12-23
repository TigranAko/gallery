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
  private const val PROGRESS_INTERVAL_MS = 1500L
  private const val MIN_FREE_DISK_BYTES = 1L shl 30
  private const val MIN_FREE_RAM_BYTES = 512L shl 20

  /** A downloaded or imported model that can be compiled for the NPU. */
  data class CompileTarget(
    val key: String,
    val displayName: String,
    val path: String,
    val maxTokens: Int,
    val fileSizeBytes: Long,
    val acceleratorLabel: String,
    val supportsNpu: Boolean,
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
    File(context.applicationContext.filesDir, "npu_compile_cache").apply { mkdirs() }

  fun cacheSizeBytes(context: Context): Long = cacheFiles(cacheDir(context)).sumOf { it.length() }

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
      try {
        val cache = cacheDir(appContext)
        val beforeFiles = cacheFiles(cache)
        _state.value =
          CompileState.Running(
            targetName = target.displayName,
            elapsedMs = 0L,
            cacheBytes = beforeFiles.sumOf { it.length() },
            lastLog = "Initializing NPU engine…",
          )
        val outcome =
          coroutineScope {
            val work = async(Dispatchers.IO) {
              compileBlocking(appContext, target, cache, beforeFiles)
            }
            while (!work.isCompleted) {
              delay(PROGRESS_INTERVAL_MS)
              val elapsed = System.currentTimeMillis() - startMs
              _state.value =
                CompileState.Running(
                  targetName = target.displayName,
                  elapsedMs = elapsed,
                  cacheBytes = cacheFiles(cache).sumOf { it.length() },
                  lastLog = lastCompileLog(appContext),
                )
            }
            work.await()
          }
        success = outcome.success
        message = outcome.message
        elapsedMs = System.currentTimeMillis() - startMs
        cacheBytes = cacheFiles(cache).sumOf { it.length() }
        val extra =
          buildReportExtra(
            context = appContext,
            target = target,
            outcome = outcome,
            elapsedMs = elapsedMs,
            cache = cache,
            cacheBytes = cacheBytes,
            freeDiskBytes = cache.usableSpace,
          )
        reportName =
          NpuDiagnostics.save(
            context = appContext,
            reason = if (success) "npu-compile" else "npu-compile-failed",
            extra = extra,
          )
      } catch (t: Throwable) {
        Log.e(TAG, "NPU compilation crashed", t)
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
                },
            )
        } catch (_: Throwable) {}
      } finally {
        _state.value =
          CompileState.Finished(
            targetName = target.displayName,
            success = success,
            message = message,
            elapsedMs = elapsedMs,
            cacheBytes = cacheBytes,
            reportName = reportName,
          )
        running.set(false)
      }
    }
    return true
  }

  private data class CompileOutcome(val success: Boolean, val message: String, val detail: String = "")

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
    } catch (t: Throwable) {
      failure = t
      Log.e(TAG, "NPU compilation failed for ${target.displayName}", t)
    } finally {
      try {
        engine.close()
      } catch (_: Throwable) {}
      ExperimentalFlags.enableBenchmark = false
      ExperimentalFlags.enableSpeculativeDecoding = false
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
        appendLine(outcome.detail)
      }
    }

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
