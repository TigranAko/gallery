/*
 * Copyright 2026 TigranAko
 * SPDX-License-Identifier: Apache-2.0
 */

package com.google.ai.edge.gallery.ui.home

import android.content.Context
import android.os.Build
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.google.ai.edge.gallery.common.NpuModelCompiler
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.DEFAULT_MAX_TOKEN
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerUiState
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerViewModel
import java.io.File
import java.util.Locale

/**
 * Dialog that precompiles a LiteRT-LM model for the local Hexagon NPU.
 *
 * Opened from the navigation drawer so compilation is a top-level action rather than a settings
 * subsection. Closing the dialog does not interrupt a running compile job.
 */
@Composable
fun NpuCompileDialog(modelManagerViewModel: ModelManagerViewModel, onDismissed: () -> Unit) {
  Dialog(onDismissRequest = onDismissed) {
    Card(modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp)) {
      Column(
        modifier = Modifier.padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.SpaceBetween,
        ) {
          Text(
            "Compile NPU model",
            style = MaterialTheme.typography.titleLarge,
            modifier = Modifier.weight(1f),
          )
          TextButton(onClick = onDismissed) { Text("Close") }
        }
        Column(
          modifier = Modifier.verticalScroll(rememberScrollState()),
          verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          NpuCompileSection(modelManagerViewModel = modelManagerViewModel)
        }
      }
    }
  }
}

/**
 * Precompiles a LiteRT-LM model for the local Hexagon NPU.
 *
 * Compilation initializes a LiteRT-LM [Engine] with the NPU backend and the same persistent cache
 * directory that NPU chat uses. The first initialization runs the compiler plugin and writes the
 * compiled QNN context to disk; later chat starts reuse it.
 */
@Composable
fun NpuCompileSection(modelManagerViewModel: ModelManagerViewModel) {
  val context = LocalContext.current
  val uiState by modelManagerViewModel.uiState.collectAsStateWithLifecycle()
  val compileState by NpuModelCompiler.state.collectAsStateWithLifecycle()
  val appContext = context.applicationContext
  val candidates =
    remember(uiState.tasks, uiState.modelDownloadStatus, uiState.modelImportingUpdateTrigger) {
      buildCompileCandidates(appContext, uiState)
    }
  var selectedPath by remember { mutableStateOf<String?>(null) }
  LaunchedEffect(candidates) {
    if (candidates.none { it.path == selectedPath }) {
      selectedPath = candidates.firstOrNull()?.path
    }
  }
  val selected = candidates.firstOrNull { it.path == selectedPath }
  val running = compileState is NpuModelCompiler.CompileState.Running
  var idleCacheBytes by remember { mutableStateOf(0L) }
  LaunchedEffect(candidates.size, compileState) {
    if (!running) {
      idleCacheBytes =
        when (val state = compileState) {
          is NpuModelCompiler.CompileState.Finished -> state.cacheBytes
          else -> NpuModelCompiler.cacheSizeBytes(appContext)
        }
    }
  }
  val cacheBytes =
    when (val state = compileState) {
      is NpuModelCompiler.CompileState.Running -> state.cacheBytes
      is NpuModelCompiler.CompileState.Finished -> state.cacheBytes
      else -> idleCacheBytes
    }
  val soc = Build.SOC_MODEL.ifBlank { Build.HARDWARE }

  Column(
    modifier = Modifier.fillMaxWidth(),
    verticalArrangement = Arrangement.spacedBy(4.dp),
  ) {
    Text(
      "Compile model for this NPU",
      style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.Medium),
    )
    Text(
      "Precompiles a downloaded or imported .litertlm model into the persistent NPU cache " +
        "shared with NPU chat. The first compile can take 1-10 minutes and several GB of RAM; " +
        "close other apps and keep the app in the foreground notification while it compiles " +
        "(you can turn the screen off). Select the NPU accelerator in the model settings to run " +
        "the compiled model on the Hexagon NPU.",
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    Text(
      "SoC: $soc • LiteRT-LM ${NpuModelCompiler.LITERTLM_VERSION} • " +
        "NPU plugin ${NpuModelCompiler.NPU_RUNTIME_VERSION} • QNN ${NpuModelCompiler.QNN_VERSION}",
      style = MaterialTheme.typography.bodySmall,
      color =
        if (soc.contains("SM8635", ignoreCase = true)) MaterialTheme.colorScheme.onSurfaceVariant
        else MaterialTheme.colorScheme.error,
    )
    Text(
      "Persistent cache: files/${NpuModelCompiler.CACHE_DIR_NAME} (${bytesToMb(cacheBytes)} MB)",
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
    )

    if (candidates.isEmpty()) {
      Text(
        "No downloaded or imported .litertlm models found. Download or import a model first.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    } else {
      Column(modifier = Modifier.selectableGroup()) {
        for (candidate in candidates) {
          val enabled = !running
          Row(
            modifier =
              Modifier.fillMaxWidth()
                .selectable(
                  selected = candidate.path == selectedPath,
                  enabled = enabled,
                  role = Role.RadioButton,
                  onClick = { selectedPath = candidate.path },
                )
                .padding(vertical = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            RadioButton(selected = candidate.path == selectedPath, onClick = null, enabled = enabled)
            val npuStatus =
              when {
                !candidate.supportsNpu -> "NPU not declared"
                candidate.npuAddedByF6Override -> "NPU allowed (F6 override)"
                else -> "NPU allowed"
              }
            Column(modifier = Modifier.padding(start = 8.dp).weight(1f)) {
              Text(
                candidate.displayName,
                style = MaterialTheme.typography.bodyMedium,
              )
              Text(
                "${bytesToMb(candidate.fileSizeBytes)} MB • maxTokens=${candidate.maxTokens} • " +
                  "accelerators=${candidate.acceleratorLabel} • $npuStatus",
                style = MaterialTheme.typography.bodySmall,
                color =
                  if (candidate.supportsNpu) MaterialTheme.colorScheme.onSurfaceVariant
                  else MaterialTheme.colorScheme.error,
              )
            }
          }
        }
      }
    }

    OutlinedButton(
      enabled = selected != null && !running,
      onClick = {
        val target = selected ?: return@OutlinedButton
        NpuModelCompiler.start(appContext, target)
      },
    ) {
      Text(if (running) "Compiling…" else "Compile model for this NPU")
    }

    when (val state = compileState) {
      is NpuModelCompiler.CompileState.Running -> {
        Text(
          "Compiling ${state.targetName}… ${state.elapsedMs / 1000}s • cache " +
            "${bytesToMb(state.cacheBytes)} MB",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
          state.lastLog.ifBlank { "Waiting for logcat output…" },
          style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
      is NpuModelCompiler.CompileState.Finished -> {
        Text(
          state.message,
          style = MaterialTheme.typography.bodySmall,
          color =
            if (state.success) MaterialTheme.colorScheme.onSurfaceVariant
            else MaterialTheme.colorScheme.error,
        )
        Text(
          "${state.targetName}: ${state.elapsedMs / 1000}s • cache " +
            "${bytesToMb(state.cacheBytes)} MB" +
            (state.reportName?.let { " • report Downloads/$it" } ?: " • report not saved"),
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
      else -> {}
    }
  }
}

private fun buildCompileCandidates(
  context: Context,
  uiState: ModelManagerUiState,
): List<NpuModelCompiler.CompileTarget> {
  val targets = LinkedHashMap<String, NpuModelCompiler.CompileTarget>()
  for (task in uiState.tasks) {
    for (model in task.models) {
      if (!model.isLiteRtLm) continue
      val path =
        try {
          model.getPath(context)
        } catch (_: Throwable) {
          continue
        }
      if (!path.endsWith(".litertlm", ignoreCase = true)) continue
      if (targets.containsKey(path)) continue
      val file = File(path)
      if (!file.isFile) continue
      val maxTokens =
        model.getIntConfigValue(key = ConfigKeys.MAX_TOKENS, defaultValue = DEFAULT_MAX_TOKEN)
      val accelerators =
        model.backendSpec.accelerators.joinToString("/") { it.label }.ifBlank { "CPU" }
      targets[path] =
        NpuModelCompiler.CompileTarget(
          key = path,
          displayName = model.displayName.ifBlank { model.name },
          path = path,
          maxTokens = maxTokens,
          fileSizeBytes = file.length(),
          acceleratorLabel = accelerators,
          supportsNpu = model.supportsNpu,
          npuAddedByF6Override = model.backendSpec.npuAddedByF6Override,
        )
    }
  }
  return targets.values.sortedBy { it.displayName.lowercase() }
}

private fun bytesToMb(bytes: Long): String =
  String.format(Locale.US, "%.1f", bytes / (1024.0 * 1024.0))
