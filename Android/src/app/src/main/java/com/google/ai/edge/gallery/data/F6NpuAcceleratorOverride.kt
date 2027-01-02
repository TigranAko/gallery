/*
 * Copyright 2026 TigranAko
 * SPDX-License-Identifier: Apache-2.0
 */

package com.google.ai.edge.gallery.data

import com.google.ai.edge.gallery.huggingface.isLiteRtLmFileName

/** Result of applying the Poco F6 (SM8635) NPU accelerator override. */
data class F6NpuAcceleratorOverrideResult(
  val accelerators: List<Accelerator>,
  val addedNpu: Boolean,
)

/**
 * Appends [Accelerator.NPU] to the end of [accelerators] for LiteRT-LM `.litertlm` LLM models on
 * Poco F6 (SM8635). Existing order and the default accelerator are preserved, and models that
 * already declare NPU are left unchanged.
 *
 * This is a pure helper so the behavior can be unit-tested without an Android device.
 */
fun applyF6NpuAcceleratorOverride(
  accelerators: List<Accelerator>,
  modelFileName: String,
  runtimeType: RuntimeType,
  isLlmModel: Boolean,
  isTargetDevice: Boolean,
): F6NpuAcceleratorOverrideResult {
  if (
    !isTargetDevice ||
      !isLlmModel ||
      runtimeType != RuntimeType.LITERT_LM ||
      !isLiteRtLmFileName(modelFileName) ||
      Accelerator.NPU in accelerators
  ) {
    return F6NpuAcceleratorOverrideResult(accelerators = accelerators, addedNpu = false)
  }
  return F6NpuAcceleratorOverrideResult(
    accelerators = accelerators + Accelerator.NPU,
    addedNpu = true,
  )
}
