package com.nova.companion

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Intent
import android.graphics.Path
import android.graphics.Rect
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject

/**
 * Accessibility service + bridge endpoint. Enforcement order mirrors
 * NOVA-side gates, on-device: master switch -> session expiry ->
 * blocklist/session scope against the CURRENT foreground package ->
 * password refusal. Any toggle off refuses every action (status
 * still answers so NOVA can diagnose which switch is off).
 */
class NovaAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: NovaAccessibilityService? = null
            private set

        private const val CHANNEL_ID = "nova_phone_control"
        private const val NOTIFICATION_ID = 8718
        private const val MAX_NODES = 300
        private const val MAX_TEXT = 500
    }

    private var bridge: BridgeServer? = null

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        bridge = BridgeServer(this) { action, params, guard ->
            handleAction(action, params, guard)
        }.also { it.start() }
        refreshNotification()
        CompanionState.audit(this, "service", "connected")
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Actions read rootInActiveWindow on demand; no event stream
        // is recorded or sent anywhere.
    }

    override fun onInterrupt() {
        // Nothing in progress to interrupt; gestures are fire-and-check.
    }

    override fun onDestroy() {
        bridge?.stop()
        bridge = null
        if (instance === this) instance = null
        cancelNotification()
        CompanionState.audit(this, "service", "destroyed")
        super.onDestroy()
    }

    /** Called by the master switch / Stop button. */
    fun refreshNotification() {
        if (CompanionState.masterOn(this)) showNotification() else cancelNotification()
    }

    private fun showNotification() {
        val manager = getSystemService(NotificationManager::class.java) ?: return
        manager.createNotificationChannel(
            NotificationChannel(
                CHANNEL_ID, "NOVA phone control",
                NotificationManager.IMPORTANCE_LOW
            )
        )
        val stopIntent = PendingIntent.getBroadcast(
            this, 0,
            Intent(this, StopReceiver::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val openIntent = PendingIntent.getActivity(
            this, 1,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification = Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle("NOVA phone control is ON")
            .setContentText("Tap Stop to turn the companion master switch off.")
            .setContentIntent(openIntent)
            .setOngoing(true)
            .addAction(
                Notification.Action.Builder(null, "Stop", stopIntent).build()
            )
            .build()
        try {
            manager.notify(NOTIFICATION_ID, notification)
        } catch (e: SecurityException) {
            // POST_NOTIFICATIONS not granted; switch still works in-app.
        }
    }

    private fun cancelNotification() {
        try {
            getSystemService(NotificationManager::class.java)
                ?.cancel(NOTIFICATION_ID)
        } catch (e: Exception) {
            // Best effort.
        }
    }

    // -- bridge dispatch -----------------------------------------------------

    private fun handleAction(
        action: String,
        params: JSONObject,
        guard: JSONObject
    ): JSONObject {
        val master = CompanionState.masterOn(this)
        val foreground = foregroundPackage()
        if (action == "status") {
            return JSONObject()
                .put("ok", true)
                .put("accessibility_on", true)
                .put("master_on", master)
                .put("package", foreground ?: JSONObject.NULL)
                .put("version", "0.1.0")
        }
        if (!master) {
            return refuse(action, "companion master switch is off")
        }
        if (!GuardLogic.sessionValid(guard.optString("session_expires_at"))) {
            return refuse(action, "no valid phone session (expired or missing)")
        }
        val blocklist = CompanionState.blocklist(this) + jsonStrings(guard.optJSONArray("blocklist"))
        val scope = jsonStrings(guard.optJSONArray("session_apps"))
        val key = params.optString("key").lowercase()
        val isEscape = action == "key" && key in GuardLogic.ESCAPE_KEYS

        // Our own UI shows the pairing token: never read or tap it.
        if (foreground == packageName && !isEscape) {
            return refuse(action, "companion app itself is never controlled")
        }
        if (!isEscape && foreground != null) {
            GuardLogic.matchesAny(foreground, blocklist)?.let {
                return refuse(action, "foreground app is blocklisted (matches '$it')")
            }
            if (scope.isNotEmpty() && action != "open_app" &&
                GuardLogic.matchesAny(foreground, scope) == null
            ) {
                return refuse(action, "foreground app is outside the approved session scope")
            }
        }

        val result = when (action) {
            "screen" -> doScreen(foreground)
            "tap" -> doTap(params)
            "type" -> doType(params)
            "swipe" -> doSwipe(params)
            "open_app" -> doOpenApp(params, blocklist, scope)
            "key" -> doKey(key)
            else -> error("unknown action")
        }
        val detail = if (action == "type") {
            "text_len=${params.optString("text").length} ok=${result.optBoolean("ok")}"
        } else {
            "pkg=${foreground ?: "?"} ok=${result.optBoolean("ok")}"
        }
        CompanionState.audit(this, action, detail)
        return result
    }

    private fun refuse(action: String, message: String): JSONObject {
        CompanionState.audit(this, action, "refused $message")
        return error(message)
    }

    private fun error(message: String): JSONObject =
        JSONObject().put("ok", false).put("error", message)

    private fun jsonStrings(array: JSONArray?): List<String> {
        if (array == null) return emptyList()
        return (0 until array.length()).mapNotNull { i ->
            array.optString(i).takeIf { it.isNotBlank() }
        }
    }

    private fun foregroundPackage(): String? =
        rootInActiveWindow?.packageName?.toString()

    // -- actions ---------------------------------------------------------------

    private fun doScreen(foreground: String?): JSONObject {
        val root = rootInActiveWindow
            ?: return error("no active window (screen locked or app switching)")
        val nodes = JSONArray()
        collectNodes(root, nodes, depth = 0)
        return JSONObject()
            .put("ok", true)
            .put("package", foreground ?: root.packageName?.toString() ?: JSONObject.NULL)
            .put("nodes", nodes)
            .put("truncated", nodes.length() >= MAX_NODES)
    }

    private fun collectNodes(node: AccessibilityNodeInfo, out: JSONArray, depth: Int) {
        if (out.length() >= MAX_NODES || depth > 40) return
        val bounds = Rect()
        node.getBoundsInScreen(bounds)
        val password = node.isPassword
        val text = node.text?.toString()
        val item = JSONObject()
            .put("label", node.contentDescription?.toString()?.take(MAX_TEXT) ?: JSONObject.NULL)
            .put("class", node.className?.toString() ?: JSONObject.NULL)
            .put("package", node.packageName?.toString() ?: JSONObject.NULL)
            .put("bounds", "[${bounds.left},${bounds.top}][${bounds.right},${bounds.bottom}]")
            .put("x", bounds.centerX())
            .put("y", bounds.centerY())
            .put("clickable", node.isClickable)
            .put("editable", node.isEditable)
            .put("focused", node.isFocused)
            .put("enabled", node.isEnabled)
            .put("scrollable", node.isScrollable)
            .put("password", password)
        if (password) {
            // Never return password-node text or hint.
            item.put("text", JSONObject.NULL)
            item.put("field_type", "password")
        } else {
            item.put("text", text?.take(MAX_TEXT) ?: JSONObject.NULL)
            if (Build.VERSION.SDK_INT >= 26) {
                item.put("hint", node.hintText?.toString()?.take(MAX_TEXT) ?: JSONObject.NULL)
            }
        }
        // Only emit nodes that carry information or affordances.
        if (text != null || node.contentDescription != null ||
            node.isClickable || node.isEditable || node.isScrollable
        ) {
            out.put(item)
        }
        for (i in 0 until node.childCount) {
            if (out.length() >= MAX_NODES) break
            node.getChild(i)?.let { collectNodes(it, out, depth + 1) }
        }
    }

    private fun findNode(query: String): AccessibilityNodeInfo? {
        val root = rootInActiveWindow ?: return null
        val q = query.trim().lowercase()
        if (q.isEmpty()) return null
        var contains: AccessibilityNodeInfo? = null
        fun walk(node: AccessibilityNodeInfo, depth: Int): AccessibilityNodeInfo? {
            if (depth > 40) return null
            val text = node.text?.toString()?.trim()?.lowercase()
            val label = node.contentDescription?.toString()?.trim()?.lowercase()
            if (text == q || label == q) return node
            if (contains == null &&
                ((text != null && q in text) || (label != null && q in label))
            ) {
                contains = node
            }
            for (i in 0 until node.childCount) {
                node.getChild(i)?.let { child ->
                    walk(child, depth + 1)?.let { return it }
                }
            }
            return null
        }
        return walk(root, 0) ?: contains
    }

    private fun gestureTap(x: Float, y: Float): Boolean {
        val path = Path().apply { moveTo(x, y) }
        val stroke = GestureDescription.StrokeDescription(path, 0, 80)
        return dispatchGesture(
            GestureDescription.Builder().addStroke(stroke).build(), null, null
        )
    }

    private fun doTap(params: JSONObject): JSONObject {
        val target = params.optString("target").ifBlank { params.optString("label") }
        if (target.isNotBlank()) {
            val node = findNode(target)
                ?: return error("tap target not found on screen: '$target'")
            var clickable: AccessibilityNodeInfo? = node
            while (clickable != null && !clickable.isClickable) {
                clickable = clickable.parent
            }
            if (clickable != null &&
                clickable.performAction(AccessibilityNodeInfo.ACTION_CLICK)
            ) {
                return JSONObject().put("ok", true).put("tapped", target)
            }
            val bounds = Rect()
            node.getBoundsInScreen(bounds)
            return if (gestureTap(bounds.centerX().toFloat(), bounds.centerY().toFloat())) {
                JSONObject().put("ok", true).put("tapped", target)
            } else {
                error("tap gesture was not dispatched")
            }
        }
        if (!params.has("x") || !params.has("y")) {
            return error("tap needs x+y coordinates or a target/label")
        }
        val x = params.optDouble("x").toFloat()
        val y = params.optDouble("y").toFloat()
        return if (gestureTap(x, y)) {
            JSONObject().put("ok", true).put("x", x).put("y", y)
        } else {
            error("tap gesture was not dispatched")
        }
    }

    private fun doType(params: JSONObject): JSONObject {
        val text = params.optString("text")
        if (GuardLogic.isPasswordFieldType(params.optString("field_type"))) {
            return error("refused: typing into password/OTP/PIN fields is never allowed")
        }
        val target = params.optString("target").ifBlank { params.optString("label") }
        val node = when {
            target.isNotBlank() -> findNode(target)
            else -> rootInActiveWindow?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        } ?: return error("no target/focused field to type into")
        if (node.isPassword) {
            return error("refused: target is a password field; Kai must enter secrets directly")
        }
        val labelText = listOfNotNull(
            node.contentDescription?.toString(),
            if (Build.VERSION.SDK_INT >= 26) node.hintText?.toString() else null,
            target.takeIf { it.isNotBlank() }
        ).joinToString(" ")
        if (GuardLogic.isPasswordLabel(labelText)) {
            return error("refused: target field looks like a password/OTP/PIN field")
        }
        if (!node.isEditable) {
            return error("target field is not editable")
        }
        node.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        val existing = node.text?.toString() ?: ""
        val args = Bundle().apply {
            putCharSequence(
                AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE,
                existing + text
            )
        }
        if (!node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
            return error("set-text action failed (field may not accept it)")
        }
        var submitted = false
        if (params.optBoolean("submit")) {
            submitted = if (Build.VERSION.SDK_INT >= 30) {
                node.performAction(AccessibilityNodeInfo.ACTION_IME_ENTER)
            } else {
                false
            }
        }
        return JSONObject()
            .put("ok", true)
            .put("typed_len", text.length)
            .put("submitted", submitted)
    }

    private fun doSwipe(params: JSONObject): JSONObject {
        val x1 = params.optDouble("x1").toFloat()
        val y1 = params.optDouble("y1").toFloat()
        val x2 = params.optDouble("x2").toFloat()
        val y2 = params.optDouble("y2").toFloat()
        val duration = params.optLong("duration_ms", 300).coerceIn(50, 5000)
        val path = Path().apply {
            moveTo(x1, y1)
            lineTo(x2, y2)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0, duration)
        val dispatched = dispatchGesture(
            GestureDescription.Builder().addStroke(stroke).build(), null, null
        )
        return if (dispatched) {
            JSONObject().put("ok", true)
        } else {
            error("swipe gesture was not dispatched")
        }
    }

    private fun doOpenApp(
        params: JSONObject,
        blocklist: List<String>,
        scope: List<String>
    ): JSONObject {
        val app = params.optString("app")
        var pkg = params.optString("package")
        if (pkg.isBlank() && app.contains('.') && !app.contains(' ')) {
            pkg = app
        }
        if (pkg.isBlank()) {
            pkg = resolvePackageByLabel(app)
                ?: return error("app not found by name: '$app'")
        }
        if (pkg == packageName) {
            return error("companion app itself is never controlled")
        }
        GuardLogic.matchesAny(pkg, blocklist)?.let {
            return error("app '$pkg' is blocklisted (matches '$it')")
        }
        if (app.isNotBlank()) {
            GuardLogic.matchesAny(app, blocklist)?.let {
                return error("app '$app' is blocklisted (matches '$it')")
            }
        }
        if (scope.isNotEmpty() &&
            GuardLogic.matchesAny(pkg, scope) == null &&
            GuardLogic.matchesAny(app, scope) == null
        ) {
            return error("app '$pkg' is outside the approved session scope")
        }
        val intent = packageManager.getLaunchIntentForPackage(pkg)
            ?: return error("app '$pkg' has no launchable activity")
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        startActivity(intent)
        return JSONObject().put("ok", true).put("package", pkg)
    }

    private fun resolvePackageByLabel(label: String): String? {
        val query = label.trim().lowercase()
        if (query.isEmpty()) return null
        val launcher = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val activities = packageManager.queryIntentActivities(launcher, 0)
        var contains: String? = null
        for (info in activities) {
            val name = info.loadLabel(packageManager).toString().trim().lowercase()
            if (name == query) return info.activityInfo.packageName
            if (contains == null && query in name) {
                contains = info.activityInfo.packageName
            }
        }
        return contains
    }

    private fun doKey(key: String): JSONObject {
        val ok = when (key) {
            "back" -> performGlobalAction(GLOBAL_ACTION_BACK)
            "home" -> performGlobalAction(GLOBAL_ACTION_HOME)
            "recents" -> performGlobalAction(GLOBAL_ACTION_RECENTS)
            "power" -> if (Build.VERSION.SDK_INT >= 28) {
                performGlobalAction(GLOBAL_ACTION_LOCK_SCREEN)
            } else {
                false
            }
            "volume_up", "volume_down" -> {
                val audio = getSystemService(AudioManager::class.java)
                audio?.adjustStreamVolume(
                    AudioManager.STREAM_MUSIC,
                    if (key == "volume_up") AudioManager.ADJUST_RAISE
                    else AudioManager.ADJUST_LOWER,
                    0
                )
                audio != null
            }
            "enter" -> {
                val node = rootInActiveWindow
                    ?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
                node != null && Build.VERSION.SDK_INT >= 30 &&
                    node.performAction(AccessibilityNodeInfo.ACTION_IME_ENTER)
            }
            "backspace" -> {
                val node = rootInActiveWindow
                    ?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
                if (node == null || node.isPassword) {
                    false
                } else {
                    val current = node.text?.toString() ?: ""
                    val args = Bundle().apply {
                        putCharSequence(
                            AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE,
                            current.dropLast(1)
                        )
                    }
                    node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
                }
            }
            "tab" -> {
                val root = rootInActiveWindow
                val focused = root?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
                val next = focused?.focusSearch(android.view.View.FOCUS_FORWARD)
                next?.performAction(AccessibilityNodeInfo.ACTION_FOCUS) ?: false
            }
            else -> return error("unsupported key: '$key'")
        }
        return if (ok) {
            JSONObject().put("ok", true).put("key", key)
        } else {
            error("key action failed: '$key'")
        }
    }
}
