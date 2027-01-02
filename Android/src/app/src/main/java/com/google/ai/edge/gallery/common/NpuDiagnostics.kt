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
import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.os.PowerManager
import android.os.Process
import android.provider.MediaStore
import android.util.Log
import com.google.ai.edge.gallery.BuildConfig
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Fork-specific diagnostics for the Qualcomm NPU backend on the Poco F6 (SM8635).
 *
 * The app continuously records its own logcat output (Android only exposes the app's own log
 * entries to it, no READ_LOGS permission is needed). When chat initialization fails or the user
 * taps "Save diagnostic logs" in settings, the recent logcat plus device/ABI/library information is
 * written to the Gallery-F6-NPU/logs subdirectory of the public Downloads collection so it can be
 * retrieved without adb.
 */
object NpuDiagnostics {
  private const val TAG = "AGNpuDiagnostics"
  private const val DOWNLOADS_SUBDIR = "Gallery-F6-NPU/logs"
  private const val LOGCAT_FILE = "gallery-logcat.txt"
  private const val LOGCAT_ROTATE_KB = 2048
  private const val LOGCAT_ROTATE_COUNT = 5
  private const val MAX_LOGCAT_BYTES = 8 * 1024 * 1024
  private const val PREVIOUS_SESSIONS = 3
  private const val COMPILE_TIMELINE_FILE = "npu-compile-timeline.txt"
  private const val NATIVE_CRASH_FILE = "native-crash.txt"
  private const val JOURNAL_TAIL_LINES = 260

  private val KEY_NATIVE_LIBS =
    listOf(
      "liblitertlm_jni.so",
      "libLiteRt.so",
      "libLiteRtDispatch_Qualcomm.so",
      "libLiteRtCompilerPlugin_Qualcomm.so",
      "libQnnHtp.so",
      "libQnnHtpPrepare.so",
      "libQnnHtpV73Skel.so",
      "libQnnHtpV73Stub.so",
      "libQnnSystem.so",
      "libf6npu_patch.so",
    )

  @Volatile private var captureStarted = false

  /**
   * Starts a long-running `logcat -f` process that records this app's own log messages into the
   * app cache directory. The process is a child of the app and dies with it; whatever was flushed
   * to disk before a native crash is still recoverable on the next launch.
   */
  fun startCapture(context: Context) {
    if (captureStarted) return
    captureStarted = true
    val appContext = context.applicationContext
    Thread(
        {
          try {
            val dir = logcatDir(appContext)
            dir.mkdirs()
            // Preserve the log files and compile journal of previous app runs (a native crash
            // kills this process before a report can be written; the data is recovered on the
            // next launch).
            val abortedCompile = archivePreviousSession(dir)
            val process =
              ProcessBuilder(
                  "logcat",
                  "-b",
                  "main,crash,system",
                  "-v",
                  "threadtime",
                  "--pid=${Process.myPid()}",
                  "-f",
                  File(dir, LOGCAT_FILE).absolutePath,
                  "-r",
                  LOGCAT_ROTATE_KB.toString(),
                  "-n",
                  LOGCAT_ROTATE_COUNT.toString(),
                )
                .redirectErrorStream(true)
                .start()
            if (abortedCompile) {
              // The previous run died while NPU compilation was still in progress (native abort
              // or LMK/SIGKILL). Persist a report automatically so no manual action is needed.
              try {
                save(
                  appContext,
                  reason = "npu-compile-aborted",
                  extra =
                    "previous_session_aborted=true\n" +
                      "A previous NPU compile did not finish cleanly. See the compile journal " +
                      "and native crash marker sections below.",
                )
              } catch (_: Throwable) {}
            }
            // Drain the stream so the child process never blocks on a full pipe.
            process.inputStream.bufferedReader().forEachLine { line ->
              if (line.contains("Invalid") || line.contains("error", ignoreCase = true)) {
                Log.w(TAG, "logcat: $line")
              }
            }
            val exit = process.waitFor()
            Log.w(TAG, "logcat capture exited with code $exit")
          } catch (t: Throwable) {
            Log.w(TAG, "Failed to start logcat capture", t)
          }
        },
        "gallery-logcat-capture",
      )
      .apply { isDaemon = true }
      .start()
  }

  /**
   * Saves a diagnostic report into the Gallery-F6-NPU/logs subdirectory of the public Downloads
   * collection.
   *
   * @return the saved file's path relative to Downloads (Gallery-F6-NPU/logs/<file name>), or null
   *   when saving failed.
   */
  fun save(context: Context, reason: String, extra: String? = null): String? {
    return try {
      val timestamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
      val safeReason = reason.replace(Regex("[^A-Za-z0-9._-]"), "-")
      val displayName = "gallery-f6-diagnostics-$timestamp-$safeReason.txt"
      val report = buildReport(context.applicationContext, reason, extra)
      writeToDownloads(context.applicationContext, displayName, report)
      val relativePath = "$DOWNLOADS_SUBDIR/$displayName"
      Log.i(TAG, "Diagnostics saved to Downloads/$relativePath")
      relativePath
    } catch (t: Throwable) {
      Log.e(TAG, "Failed to save diagnostics", t)
      null
    }
  }

  private fun buildReport(context: Context, reason: String, extra: String?): String =
    buildString {
      appendLine("Gallery F6 NPU diagnostics")
      appendLine("========================")
      appendLine("saved_at=${Date()}")
      appendLine("reason=$reason")
      if (!extra.isNullOrBlank()) {
        appendLine()
        appendLine("== Context ==")
        appendLine(extra)
      }
      appendLine()
      append(deviceSection(context))
      appendLine()
      append(nativeLibrarySection(context))
      appendLine()
      appendLine("== NPU compile journal ==")
      append(compileJournalSection(context))
      appendLine()
      appendLine("== Native crash markers ==")
      append(nativeCrashSection(context))
      appendLine()
      appendLine("== Logcat (this app only) ==")
      append(readLogcatTail(context))
    }

  private fun deviceSection(context: Context): String =
    buildString {
      appendLine("== Device ==")
      appendLine("app=${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE}) fork=f6-npu")
      appendLine("manufacturer=${Build.MANUFACTURER}")
      appendLine("brand=${Build.BRAND}")
      appendLine("model=${Build.MODEL}")
      appendLine("device=${Build.DEVICE}")
      appendLine("product=${Build.PRODUCT}")
      appendLine("board=${Build.BOARD}")
      appendLine("hardware=${Build.HARDWARE}")
      appendLine("soc_manufacturer=${Build.SOC_MANUFACTURER}")
      appendLine("soc_model=${Build.SOC_MODEL}")
      appendLine("android=${Build.VERSION.RELEASE} sdk=${Build.VERSION.SDK_INT}")
      appendLine("fingerprint=${Build.FINGERPRINT}")
      appendLine("abis=${Build.SUPPORTED_ABIS.joinToString(",")}")
      appendLine("cpu_abi=${Build.CPU_ABI}")
      appendLine("os_version=${System.getProperty("os.version")} os_arch=${System.getProperty("os.arch")}")
      appendLine("processors=${Runtime.getRuntime().availableProcessors()}")
      val powerManager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
      if (powerManager != null) {
        try {
          appendLine("thermal_status=${powerManager.currentThermalStatus}")
        } catch (t: Throwable) {
          appendLine("thermal_status=unavailable (${t})")
        }
      }
      val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
      val memoryInfo = ActivityManager.MemoryInfo()
      activityManager.getMemoryInfo(memoryInfo)
      appendLine(
        "mem_total_mb=${memoryInfo.totalMem / 1024 / 1024} " +
          "mem_avail_mb=${memoryInfo.availMem / 1024 / 1024} " +
          "mem_threshold_mb=${memoryInfo.threshold / 1024 / 1024} " +
          "low_memory=${memoryInfo.lowMemory}"
      )
      try {
        File("/proc/version").takeIf { it.exists() }?.readText()?.trim()?.let {
          appendLine("proc_version=$it")
        }
      } catch (_: Throwable) {}
    }

  private fun nativeLibrarySection(context: Context): String =
    buildString {
      appendLine("== Native libraries ==")
      val nativeDir = File(context.applicationInfo.nativeLibraryDir)
      appendLine("nativeLibraryDir=$nativeDir")
      val libs =
        nativeDir.listFiles()?.filter { it.isFile && it.name.endsWith(".so") }?.sortedBy { it.name }
          ?: emptyList()
      for (lib in libs) {
        appendLine("${lib.name} size=${lib.length()}")
      }
      appendLine()
      appendLine("== Key library hashes ==")
      for (name in KEY_NATIVE_LIBS) {
        val file = File(nativeDir, name)
        if (!file.exists()) {
          appendLine("$name missing")
          continue
        }
        val hash = try {
          sha256(file)
        } catch (t: Throwable) {
          "error:$t"
        }
        appendLine("$name size=${file.length()} sha256=$hash")
      }
    }

  /** Starts a fresh NPU compile journal for the current session. */
  fun startCompileJournal(context: Context, header: String) {
    try {
      val dir = logcatDir(context.applicationContext)
      dir.mkdirs()
      val file = File(dir, COMPILE_TIMELINE_FILE)
      FileOutputStream(file, false).use { out ->
        out.write((header + "\n").toByteArray(Charsets.UTF_8))
        out.flush()
        out.fd.sync()
      }
    } catch (t: Throwable) {
      Log.w(TAG, "Failed to start compile journal", t)
    }
  }

  /** Appends one line to the current NPU compile journal (flushed and synced to survive a crash). */
  fun appendCompileJournal(context: Context, line: String) {
    try {
      val dir = logcatDir(context.applicationContext)
      dir.mkdirs()
      val file = File(dir, COMPILE_TIMELINE_FILE)
      val clipped = if (line.length > 1200) line.take(1199) + "…" else line
      FileOutputStream(file, true).use { out ->
        out.write((clipped + "\n").toByteArray(Charsets.UTF_8))
        out.flush()
        out.fd.sync()
      }
    } catch (t: Throwable) {
      Log.w(TAG, "Failed to append compile journal", t)
    }
  }

  /** Compact memory snapshot from procfs, safe to call while the native compiler runs. */
  fun memorySnapshot(context: Context): String {
    val values = HashMap<String, String>()
    try {
      File("/proc/self/status").forEachLine { line ->
        val idx = line.indexOf(':')
        if (idx > 0) {
          val key = line.substring(0, idx).trim()
          if (key == "VmRSS" || key == "VmHWM" || key == "VmSize" || key == "VmSwap") {
            values[key] = line.substring(idx + 1).trim()
          }
        }
      }
    } catch (_: Throwable) {}
    var memAvailKb = -1L
    var swapFreeKb = -1L
    try {
      File("/proc/meminfo").forEachLine { line ->
        when {
          line.startsWith("MemAvailable:") ->
            memAvailKb = line.filter { it.isDigit() }.toLongOrNull() ?: -1L
          line.startsWith("SwapFree:") ->
            swapFreeKb = line.filter { it.isDigit() }.toLongOrNull() ?: -1L
        }
      }
    } catch (_: Throwable) {}
    val availMb =
      try {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        info.availMem / 1024 / 1024
      } catch (_: Throwable) {
        -1L
      }
    return "rss=${values["VmRSS"] ?: "?"} hwm=${values["VmHWM"] ?: "?"} " +
      "vsize=${values["VmSize"] ?: "?"} vmswap=${values["VmSwap"] ?: "?"} " +
      "mem_available_mb=$memAvailKb swap_free_mb=$swapFreeKb am_avail_mb=$availMb"
  }

  private fun tailLines(file: File, maxLines: Int): List<String> {
    if (!file.isFile) return emptyList()
    return try {
      file.readLines(Charsets.UTF_8).takeLast(maxLines)
    } catch (_: Throwable) {
      emptyList()
    }
  }

  private fun sessionDirs(dir: File): List<File> {
    val result = ArrayList<File>()
    result.add(dir)
    for (index in 0 until PREVIOUS_SESSIONS) {
      val sub = File(dir, "previous-$index")
      if (sub.isDirectory) result.add(sub)
    }
    return result
  }

  private fun compileJournalSection(context: Context): String {
    val dir = logcatDir(context.applicationContext)
    val chunks = ArrayList<String>()
    var linesLeft = JOURNAL_TAIL_LINES
    for (sessionDir in sessionDirs(dir)) {
      if (linesLeft <= 0) break
      val file = File(sessionDir, COMPILE_TIMELINE_FILE)
      val lines = tailLines(file, linesLeft)
      if (lines.isEmpty()) continue
      val label = if (sessionDir == dir) "current" else sessionDir.name
      val text = lines.joinToString("\n")
      chunks.add("-- $label (${lines.size} lines shown) --\n$text\n")
      linesLeft -= lines.size
    }
    return if (chunks.isEmpty()) "(no compile journal recorded)\n" else chunks.joinToString("")
  }

  private fun nativeCrashSection(context: Context): String {
    val dir = logcatDir(context.applicationContext)
    val chunks = ArrayList<String>()
    for (sessionDir in sessionDirs(dir)) {
      val file = File(sessionDir, NATIVE_CRASH_FILE)
      val lines = tailLines(file, 40)
      if (lines.isEmpty()) continue
      val label = if (sessionDir == dir) "current" else sessionDir.name
      chunks.add("-- $label --\n" + lines.joinToString("\n") + "\n")
    }
    return if (chunks.isEmpty()) "(no native crash marker recorded)\n" else chunks.joinToString("")
  }

  /**
   * Moves the files of the run that just ended into a rotating set of archive directories so a
   * crash log/journal is not overwritten when the app is relaunched. Returns true when the just
   * archived session had an NPU compile that did not write its final journal line.
   */
  private fun archivePreviousSession(dir: File): Boolean {
    val currentFiles = dir.listFiles()?.filter { it.isFile } ?: return false
    if (currentFiles.isEmpty()) return false
    for (index in PREVIOUS_SESSIONS - 1 downTo 0) {
      val source = File(dir, "previous-$index")
      if (!source.exists()) continue
      if (index == PREVIOUS_SESSIONS - 1) {
        source.deleteRecursively()
      } else {
        source.renameTo(File(dir, "previous-${index + 1}"))
      }
    }
    val target = File(dir, "previous-0")
    target.mkdirs()
    for (file in currentFiles) {
      file.renameTo(File(target, file.name))
    }
    val timeline = File(target, COMPILE_TIMELINE_FILE)
    if (timeline.isFile) {
      val last = tailLines(timeline, 5).lastOrNull { it.isNotBlank() } ?: ""
      if (!last.contains("event=finished")) return true
    }
    return File(target, NATIVE_CRASH_FILE).isFile
  }

  /**
   * Returns the last [maxBytes] of the current session's app logcat capture. Used by the
   * in-app NPU compiler to show live progress without reading system logcat again.
   */
  fun recentLogcat(context: Context, maxBytes: Int = 4096): String {
    val file = File(logcatDir(context.applicationContext), LOGCAT_FILE)
    if (!file.isFile) return ""
    val length = file.length()
    if (length <= 0) return ""
    val take = minOf(length, maxBytes.toLong()).toInt()
    return try {
      val bytes = ByteArray(take)
      RandomAccessFile(file, "r").use { raf ->
        raf.seek(length - take)
        raf.readFully(bytes)
      }
      String(bytes, Charsets.UTF_8)
    } catch (t: Throwable) {
      ""
    }
  }

  /** Byte offset of the end of the current session's logcat capture. */
  fun logcatMark(context: Context): Long {
    val file = File(logcatDir(context.applicationContext), LOGCAT_FILE)
    return if (file.isFile) file.length() else 0L
  }

  /**
   * Returns log lines appended since [mark] together with the new mark. If the capture rotated
   * (the file became shorter than [mark]), reading restarts from the beginning of the new file.
   */
  fun logcatSince(context: Context, mark: Long, maxBytes: Int = 131_072): Pair<String, Long> {
    val file = File(logcatDir(context.applicationContext), LOGCAT_FILE)
    if (!file.isFile) return "" to 0L
    val length = file.length()
    if (length <= 0) return "" to 0L
    val resetStart = if (length < mark) 0L else mark
    val start = maxOf(resetStart, length - maxBytes)
    val take = (length - start).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    if (take <= 0) return "" to length
    return try {
      val bytes = ByteArray(take)
      RandomAccessFile(file, "r").use { raf ->
        raf.seek(start)
        raf.readFully(bytes)
      }
      String(bytes, Charsets.UTF_8) to length
    } catch (t: Throwable) {
      "" to mark
    }
  }

  private fun readLogcatTail(context: Context): String {
    val dir = logcatDir(context)
    val files = ArrayList<File>()
    for (index in PREVIOUS_SESSIONS - 1 downTo 0) {
      File(dir, "previous-$index")
        .listFiles()
        ?.filter { it.isFile && it.name.startsWith(LOGCAT_FILE) }
        ?.sortedBy { it.lastModified() }
        ?.let { files.addAll(it) }
    }
    dir.listFiles()
      ?.filter { it.isFile && it.name.startsWith(LOGCAT_FILE) }
      ?.sortedBy { it.lastModified() }
      ?.let { files.addAll(it) }
    val chunks = ArrayList<ByteArray>()
    var total = 0
    for (file in files.asReversed()) {
      if (total >= MAX_LOGCAT_BYTES) break
      val length = file.length()
      if (length <= 0) continue
      val take = minOf(length, (MAX_LOGCAT_BYTES - total).toLong()).toInt()
      val bytes = ByteArray(take)
      try {
        RandomAccessFile(file, "r").use { raf ->
          raf.seek(length - take)
          raf.readFully(bytes)
        }
      } catch (t: Throwable) {
        return "Failed to read ${file.name}: $t\n\n${runLogcatDump()}"
      }
      chunks.add(bytes)
      total += take
    }
    if (chunks.isEmpty() || total == 0) {
      return runLogcatDump()
    }
    val out = ByteArrayOutputStream(total)
    for (chunk in chunks.asReversed()) {
      out.write(chunk)
    }
    return out.toString(Charsets.UTF_8.name())
  }

  private fun runLogcatDump(): String {
    return try {
      val process =
        ProcessBuilder(
            "logcat",
            "-d",
            "-b",
            "main,crash,system",
            "-v",
            "threadtime",
            "--pid=${Process.myPid()}",
            "-t",
            "20000",
          )
          .redirectErrorStream(true)
          .start()
      // Drain the output while the process runs; logcat can produce more than a pipe buffer.
      val output = ByteArrayOutputStream()
      val reader =
        Thread {
            process.inputStream.use { it.copyTo(output) }
          }
          .apply { isDaemon = true }
      reader.start()
      val finished = process.waitFor(10, TimeUnit.SECONDS)
      if (!finished) {
        process.destroyForcibly()
      }
      reader.join(2000)
      val bytes = output.toByteArray()
      if (bytes.isEmpty()) {
        "(logcat dump empty; finished=$finished)"
      } else {
        String(bytes, Charsets.UTF_8)
      }
    } catch (t: Throwable) {
      "Failed to run logcat dump: $t"
    }
  }

  private fun logcatDir(context: Context): File = File(context.cacheDir, "diagnostics")

  private fun writeToDownloads(context: Context, displayName: String, body: String) {
    val resolver = context.contentResolver
    val values =
      ContentValues().apply {
        put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
        put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
        put(
          MediaStore.MediaColumns.RELATIVE_PATH,
          "${Environment.DIRECTORY_DOWNLOADS}/$DOWNLOADS_SUBDIR",
        )
        put(MediaStore.MediaColumns.IS_PENDING, 1)
      }
    val uri =
      resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
        ?: throw IllegalStateException("MediaStore insert returned null")
    try {
      resolver.openOutputStream(uri)?.use { it.write(body.toByteArray(Charsets.UTF_8)) }
        ?: throw IllegalStateException("MediaStore openOutputStream returned null")
      values.clear()
      values.put(MediaStore.MediaColumns.IS_PENDING, 0)
      resolver.update(uri, values, null, null)
    } catch (t: Throwable) {
      resolver.delete(uri, null, null)
      throw t
    }
  }

  private fun sha256(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().buffered().use { input ->
      val buffer = ByteArray(1 shl 16)
      while (true) {
        val read = input.read(buffer)
        if (read < 0) break
        digest.update(buffer, 0, read)
      }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
  }
}
