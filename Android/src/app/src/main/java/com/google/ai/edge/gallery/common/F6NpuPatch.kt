/*
 * Copyright 2026 TigranAko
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

import android.os.Build
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Loads the small native `libf6npu_patch.so` helper before LiteRT-LM creates an NPU engine.
 *
 * QNN 2.53.0 marks SM8635 (Poco F6, Hexagon V73) as not supporting FP16 in its compiler SocInfo
 * table, which makes the offline op validator reject float/INT16 ops and prevents on-device NPU
 * JIT compilation. The hardware does support FP16; the helper flips that capability byte in
 * `libQnnHtpPrepare.so` before QNN compiles a graph. The helper also patches the Qualcomm
 * dispatch interface so per-run options without a Qualcomm payload are reported as unsupported
 * (compile-time NPU options stay active) instead of failing NPU inference. It is a no-op on all
 * other SoCs.
 */
object F6NpuPatch {
  private const val TAG = "AGF6NpuPatch"
  private const val SM8635 = "SM8635"
  private val loaded = AtomicBoolean(false)
  @Volatile private var dispatchOptionsShimInstalled = false

  private external fun nativeInstallDispatchOptionsShim(): Boolean

  val isTargetDevice: Boolean
    get() =
      Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
        Build.SOC_MODEL.equals(SM8635, ignoreCase = true)

  /**
   * Ensures the native FP16 capability and Qualcomm dispatch options patches are loaded. Must be
   * called before LiteRT-LM creates or initializes an NPU
   * [com.google.ai.edge.litertlm.Engine]. Safe to call repeatedly.
   */
  fun ensureLoaded(): Boolean {
    if (!isTargetDevice) return false
    if (loaded.get()) return true
    synchronized(this) {
      if (loaded.get()) return true
      try {
        System.loadLibrary("f6npu_patch")
        loaded.set(true)
        dispatchOptionsShimInstalled =
          try {
            nativeInstallDispatchOptionsShim()
          } catch (t: Throwable) {
            Log.e(TAG, "Failed to install Qualcomm dispatch options shim", t)
            false
          }
        Log.i(
          TAG,
          "Loaded libf6npu_patch.so for $SM8635 " +
            "(QNN 2.53 FP16 capability patch, dispatch_options_shim=$dispatchOptionsShimInstalled)",
        )
        return true
      } catch (t: Throwable) {
        Log.e(TAG, "Failed to load libf6npu_patch.so for $SM8635", t)
        return false
      }
    }
  }

  fun status(): String =
    when {
      !isTargetDevice -> "not applicable"
      loaded.get() && dispatchOptionsShimInstalled -> "loaded+options_shim"
      loaded.get() -> "loaded"
      else -> "not loaded"
    }
}
