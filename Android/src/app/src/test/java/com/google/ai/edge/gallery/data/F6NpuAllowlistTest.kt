/*
 * Copyright 2026 TigranAko
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.data

import com.google.gson.Gson
import com.google.gson.stream.JsonReader
import java.io.File
import java.io.StringReader
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Validates the Poco F6 (SM8635) NPU allowlist entry without needing an Android device.
 *
 * This catches the most common regression: the NPU model disappearing from the fork's allowlist,
 * the sm8635 mapping being dropped or accidentally pointing at the SM8550 precompiled model
 * (which needs 8 MB VTCM and fails on SM8635), or the model URLs/sizes being changed by accident.
 */
class F6NpuAllowlistTest {

  private fun loadAllowlist(): ModelAllowlist {
    val repoRoot = System.getProperty("repo.root")
    assertNotNull("repo.root system property is not set", repoRoot)
    val allowlistFile = File(requireNotNull(repoRoot), "model_allowlists/1_0_23.json")
    assertTrue("Allowlist file does not exist: $allowlistFile", allowlistFile.isFile)

    // The upstream allowlist intentionally contains trailing commas. The app parses it with
    // Gson, so enable the same lenient mode here.
    val reader = JsonReader(StringReader(allowlistFile.readText()))
    reader.isLenient = true
    return Gson().fromJson(reader, ModelAllowlist::class.java)
  }

  @Test
  fun npuModelIsAvailableForSm8635() {
    val allowlist = loadAllowlist()
    val npu = allowlist.models.singleOrNull { it.name == "Gemma3-1B-IT NPU" }
    assertNotNull("Gemma3-1B-IT NPU is missing from the allowlist", npu)
    npu!!

    assertEquals("npu", npu.defaultConfig?.accelerators)
    assertEquals("qualcomm_hexagon_v73", npu.deviceRequirement)

    val bySoc = npu.socToModelFiles.orEmpty()

    // SM8550 keeps the precompiled Q4 model hosted on ModelScope (no HF token needed).
    val sm8550 = bySoc["sm8550"]
    assertNotNull("No model file mapping for sm8550", sm8550)
    sm8550!!
    assertEquals("Gemma3-1B-IT_q4_ekv1280_sm8550.litertlm", sm8550.modelFile)
    assertEquals(690_143_232L, sm8550.sizeInBytes ?: -1L)
    assertTrue(
      "Unexpected URL for sm8550: ${sm8550.url}",
      sm8550.url.orEmpty().startsWith("https://modelscope.cn/"),
    )

    // SM8635 uses the SRQ INT16/INT8 model JIT-compiled on-device. The precompiled SM8550 QNN
    // contexts request 8 MB VTCM and fail on Poco F6 (4 MB VTCM).
    val sm8635 = bySoc["sm8635"]
    assertNotNull("No model file mapping for sm8635", sm8635)
    sm8635!!
    assertEquals("Gemma3-1B-IT_q8_srq_sm8635.litertlm", sm8635.modelFile)
    assertEquals(1_024_721_184L, sm8635.sizeInBytes ?: -1L)
    assertEquals(
      "https://github.com/TigranAko/gallery/releases/download/f6-npu-models-v1/" +
        "Gemma3-1B-IT_q8_srq_sm8635.litertlm",
      sm8635.url,
    )
    assertFalse(
      "sm8635 must not download the incompatible SM8550 precompiled model",
      sm8635.url.orEmpty().contains("sm8550", ignoreCase = true),
    )

    val registry = DeviceRequirementRegistry.from(allowlist)
    assertTrue(
      "SM8635 is not accepted by qualcomm_hexagon_v73",
      registry.isSatisfied("qualcomm_hexagon_v73", DeviceIdentity("24069PC21G", "sm8635")),
    )
    assertTrue(
      "SM8550 is not accepted by qualcomm_hexagon_v73",
      registry.isSatisfied("qualcomm_hexagon_v73", DeviceIdentity("SM8550", "sm8550")),
    )
    assertFalse(
      "An unrelated Tensor device must not be accepted by qualcomm_hexagon_v73",
      registry.isSatisfied("qualcomm_hexagon_v73", DeviceIdentity("Pixel 9", "tensor g4")),
    )
  }
}
