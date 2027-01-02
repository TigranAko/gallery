/*
 * Copyright 2026 TigranAko
 * SPDX-License-Identifier: Apache-2.0
 */

package com.google.ai.edge.gallery.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Validates that config dialog values are populated for configs added after initial composition,
 * without overwriting existing values.
 */
class F6NpuConfigDialogValuesTest {

  private val visualTokenBudgetKey =
    ConfigKey("visual_token_budget", "Visual token budget", 0)
  private val thinkingKey = ConfigKey("enable_thinking", "Enable thinking", 0)

  private fun booleanConfig(key: ConfigKey, defaultValue: Boolean): Config =
    Config(
      type = ConfigEditorType.BOOLEAN_SWITCH,
      key = key,
      defaultValue = defaultValue,
      valueType = ValueType.BOOLEAN,
    )

  private fun dropdownConfig(key: ConfigKey, defaultValue: String): Config =
    Config(
      type = ConfigEditorType.DROPDOWN,
      key = key,
      defaultValue = defaultValue,
      valueType = ValueType.STRING,
    )

  @Test
  fun populatesMissingConfigKeyFromInitialValues() {
    val configs =
      listOf(booleanConfig(thinkingKey, false), dropdownConfig(visualTokenBudgetKey, "2048"))
    val initialValues = mapOf(visualTokenBudgetKey.label to "1024")
    val values = mutableMapOf<String, Any>(thinkingKey.label to true)

    populateMissingConfigValues(configs = configs, initialValues = initialValues, values = values)

    assertEquals("1024", values[visualTokenBudgetKey.label])
    assertEquals(true, values[thinkingKey.label])
  }

  @Test
  fun fallsBackToConfigDefaultWhenInitialValueMissing() {
    val configs =
      listOf(booleanConfig(thinkingKey, false), dropdownConfig(visualTokenBudgetKey, "2048"))
    val values = mutableMapOf<String, Any>()

    populateMissingConfigValues(configs = configs, initialValues = emptyMap(), values = values)

    assertEquals("2048", values[visualTokenBudgetKey.label])
    assertEquals(false, values[thinkingKey.label])
  }

  @Test
  fun doesNotOverwriteUserEditedValues() {
    val configs =
      listOf(booleanConfig(thinkingKey, false), dropdownConfig(visualTokenBudgetKey, "2048"))
    val initialValues = mapOf(visualTokenBudgetKey.label to "1024")
    val values = mutableMapOf<String, Any>(visualTokenBudgetKey.label to "512")

    populateMissingConfigValues(configs = configs, initialValues = initialValues, values = values)

    assertEquals("512", values[visualTokenBudgetKey.label])
    assertEquals(false, values[thinkingKey.label])
  }

  @Test
  fun populatesConfigsAddedAfterInitialComposition() {
    val initialConfigs = listOf(booleanConfig(thinkingKey, false))
    val initialValues = mapOf(thinkingKey.label to true)
    val values = mutableMapOf<String, Any>().apply { putAll(initialValues) }

    populateMissingConfigValues(
      configs = initialConfigs,
      initialValues = initialValues,
      values = values,
    )
    assertTrue(thinkingKey.label in values)

    val updatedConfigs = initialConfigs + dropdownConfig(visualTokenBudgetKey, "2048")
    val updatedInitialValues = initialValues + (visualTokenBudgetKey.label to "1024")
    populateMissingConfigValues(
      configs = updatedConfigs,
      initialValues = updatedInitialValues,
      values = values,
    )

    assertEquals("1024", values[visualTokenBudgetKey.label])
    assertEquals(true, values[thinkingKey.label])
  }
}
