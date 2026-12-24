/*
 * Copyright 2026 TigranAko
 * SPDX-License-Identifier: Apache-2.0
 */

package com.google.ai.edge.gallery.common

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import com.google.ai.edge.gallery.MainActivity
import com.google.ai.edge.gallery.R

/**
 * Keeps the app process in the foreground while a long NPU JIT compilation runs.
 *
 * A 1B SRQ compile takes several minutes and allocates several GB of native memory while
 * serializing the compiled model. If the activity is stopped (for example the screen turns off)
 * the process becomes cached, is frozen by Android's app freezer and can be killed by LMK before
 * the cache file is written. A `dataSync` foreground service plus a partial wake lock keeps the
 * process unfrozen and lets the user turn the screen off during compilation.
 */
class NpuCompileService : Service() {
  private var wakeLock: PowerManager.WakeLock? = null

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_STOP) {
      stopForegroundCompat()
      stopSelf()
      return START_NOT_STICKY
    }
    val title = intent?.getStringExtra(EXTRA_MODEL_NAME)?.takeIf { it.isNotBlank() } ?: "model"
    try {
      createChannel()
      val launchIntent =
        Intent(this, MainActivity::class.java).apply {
          addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
        }
      val pendingIntent =
        PendingIntent.getActivity(
          this,
          0,
          launchIntent,
          PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
      val notification =
        NotificationCompat.Builder(this, CHANNEL_ID)
          .setSmallIcon(android.R.drawable.ic_dialog_info)
          .setContentTitle("Compiling NPU model")
          .setContentText("$title — keep Edge Gallery installed; you can turn the screen off")
          .setOngoing(true)
          .setOnlyAlertOnce(true)
          .setPriority(NotificationCompat.PRIORITY_LOW)
          .setCategory(NotificationCompat.CATEGORY_PROGRESS)
          .setContentIntent(pendingIntent)
          .build()
      ServiceCompat.startForeground(
        this,
        NOTIFICATION_ID,
        notification,
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.Q)
          ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
        else 0,
      )
      acquireWakeLock()
      Log.i(TAG, "NPU compile foreground service started for $title")
    } catch (t: Throwable) {
      Log.e(TAG, "Failed to start NPU compile foreground service", t)
    }
    return START_NOT_STICKY
  }

  override fun onDestroy() {
    releaseWakeLock()
    stopForegroundCompat()
    Log.i(TAG, "NPU compile foreground service stopped")
    super.onDestroy()
  }

  private fun createChannel() {
    val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
    val channel =
      NotificationChannel(CHANNEL_ID, "NPU compilation", NotificationManager.IMPORTANCE_LOW).apply {
        description = "Keeps NPU model compilation running in the background"
        setShowBadge(false)
      }
    manager.createNotificationChannel(channel)
  }

  private fun acquireWakeLock() {
    if (wakeLock?.isHeld == true) return
    val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
    wakeLock =
      pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Gallery:F6NpuCompile").apply {
        setReferenceCounted(false)
        acquire(WAKE_LOCK_TIMEOUT_MS)
      }
  }

  private fun releaseWakeLock() {
    try {
      if (wakeLock?.isHeld == true) wakeLock?.release()
    } catch (_: Throwable) {}
    wakeLock = null
  }

  @Suppress("DEPRECATION")
  private fun stopForegroundCompat() {
    try {
      ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
    } catch (_: Throwable) {}
  }

  companion object {
    private const val TAG = "AGNpuCompileService"
    private const val CHANNEL_ID = "f6_npu_compile_foreground"
    private const val NOTIFICATION_ID = 0xF6A1
    private const val EXTRA_MODEL_NAME = "model_name"
    private const val ACTION_STOP = "com.google.ai.edge.gallery.action.NPU_COMPILE_STOP"
    private const val WAKE_LOCK_TIMEOUT_MS = 30 * 60 * 1000L

    fun start(context: Context, modelName: String) {
      val appContext = context.applicationContext
      try {
        val intent =
          Intent(appContext, NpuCompileService::class.java)
            .setAction(ACTION_START)
            .putExtra(EXTRA_MODEL_NAME, modelName)
        androidx.core.content.ContextCompat.startForegroundService(appContext, intent)
      } catch (t: Throwable) {
        Log.e(TAG, "Unable to start NPU compile foreground service", t)
      }
    }

    fun stop(context: Context) {
      val appContext = context.applicationContext
      try {
        appContext.stopService(Intent(appContext, NpuCompileService::class.java))
      } catch (t: Throwable) {
        Log.e(TAG, "Unable to stop NPU compile foreground service", t)
      }
    }

    private const val ACTION_START = "com.google.ai.edge.gallery.action.NPU_COMPILE_START"
  }
}
