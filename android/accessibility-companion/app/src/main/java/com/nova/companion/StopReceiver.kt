package com.nova.companion

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent

/** Notification Stop button: master switch off, immediately. */
class StopReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        CompanionState.setMasterOn(context, false)
        NovaAccessibilityService.instance?.refreshNotification()
    }
}
