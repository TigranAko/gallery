/*
 * Copyright 2026 TigranAko
 * SPDX-License-Identifier: Apache-2.0
 */

package com.google.ai.edge.gallery.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Validates the Poco F6 (SM8635) runtime NPU accelerator override without needing an Android
 * device.
 */
class F6NpuAcceleratorOverrideTest {

  private fun applyOverride(
    accelerators: List<Accelerator>,
    modelFileName: String = "model.litertlm",
    runtimeType: RuntimeType = RuntimeType.LITERT_LM,
    isLlmModel: Boolean = true,
    isTargetDevice: Boolean = true,
  ): F6NpuAcceleratorOverrideResult =
    applyF6NpuAcceleratorOverride(
      accelerators = accelerators,
      modelFileName = modelFileName,
      runtimeType = runtimeType,
      isLlmModel = isLlmModel,
      isTargetDevice = isTargetDevice,
    )

  @Test
  fun f6AddsNpuAtEndOfLitertLmAccelerators() {
    val result = applyOverride(accelerators = listOf(Accelerator.GPU, Accelerator.CPU))

    assertEquals(listOf(Accelerator.GPU, Accelerator.CPU, Accelerator.NPU), result.accelerators)
    assertTrue(result.addedNpu)
    assertEquals(
      "Existing default accelerator must stay first",
      Accelerator.GPU,
      result.accelerators.first(),
    )
  }

  @Test
  fun nonF6DeviceLeavesAcceleratorsUnchanged() {
    val result =
      applyOverride(
        accelerators = listOf(Accelerator.GPU, Accelerator.CPU),
        isTargetDevice = false,
      )

    assertEquals(listOf(Accelerator.GPU, Accelerator.CPU), result.accelerators)
    assertFalse(result.addedNpu)
  }

  @Test
  fun nonLitertLmFileLeavesAcceleratorsUnchanged() {
    val result =
      applyOverride(
        accelerators = listOf(Accelerator.GPU, Accelerator.CPU),
        modelFileName = "model.bin",
      )

    assertEquals(listOf(Accelerator.GPU, Accelerator.CPU), result.accelerators)
    assertFalse(result.addedNpu)
  }

  @Test
  fun nonLlmAndNonLitertLmRuntimeLeaveAcceleratorsUnchanged() {
    val nonLlm =
      applyOverride(
        accelerators = listOf(Accelerator.GPU, Accelerator.CPU),
        isLlmModel = false,
      )
    assertEquals(listOf(Accelerator.GPU, Accelerator.CPU), nonLlm.accelerators)
    assertFalse(nonLlm.addedNpu)

    val aicore =
      applyOverride(
        accelerators = listOf(Accelerator.GPU, Accelerator.CPU),
        runtimeType = RuntimeType.AICORE,
      )
    assertEquals(listOf(Accelerator.GPU, Accelerator.CPU), aicore.accelerators)
    assertFalse(aicore.addedNpu)
  }

  @Test
  fun existingNpuPreservesOrderAndIsNotDuplicated() {
    val npuFirst =
      applyOverride(accelerators = listOf(Accelerator.NPU, Accelerator.GPU, Accelerator.CPU))
    assertEquals(
      listOf(Accelerator.NPU, Accelerator.GPU, Accelerator.CPU),
      npuFirst.accelerators,
    )
    assertFalse(npuFirst.addedNpu)

    val npuLast =
      applyOverride(accelerators = listOf(Accelerator.GPU, Accelerator.CPU, Accelerator.NPU))
    assertEquals(
      listOf(Accelerator.GPU, Accelerator.CPU, Accelerator.NPU),
      npuLast.accelerators,
    )
    assertFalse(npuLast.addedNpu)
  }
}
