package com.nova.companion

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentName
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast

/**
 * One screen, three toggles visible: Accessibility (system),
 * companion master switch (here), NOVA Settings switch (in NOVA).
 * All three must be ON; any OFF stops phone control immediately.
 * UI is programmatic framework widgets: no AndroidX dependency.
 */
class MainActivity : Activity() {

    private lateinit var statusView: TextView
    private lateinit var masterSwitch: Switch
    private lateinit var tokenView: TextView
    private lateinit var blocklistView: EditText
    private lateinit var auditView: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(arrayOf("android.permission.POST_NOTIFICATIONS"), 1)
        }

        val pad = (16 * resources.displayMetrics.density).toInt()
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }

        layout.addView(title("NOVA Companion"))
        layout.addView(body(
            "Phone control needs ALL THREE switches on:\n" +
                "1. Android Accessibility for this app\n" +
                "2. Companion master switch (below)\n" +
                "3. NOVA Settings -> Phone control\n" +
                "Any one off stops it immediately."
        ))

        statusView = body("")
        layout.addView(statusView)

        layout.addView(button("Open Accessibility settings") {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        })

        masterSwitch = Switch(this).apply {
            text = "Companion master switch"
            textSize = 20f
            setPadding(0, pad, 0, pad)
            setOnCheckedChangeListener { _, checked ->
                CompanionState.setMasterOn(this@MainActivity, checked)
                NovaAccessibilityService.instance?.refreshNotification()
                refresh()
            }
        }
        layout.addView(masterSwitch)

        layout.addView(title("Pairing token"))
        layout.addView(body(
            "Paste this into NOVA Settings -> Phone control. " +
                "Treat it like a password. Bridge: http://127.0.0.1:8718"
        ))
        tokenView = body("").apply { setTextIsSelectable(true) }
        layout.addView(tokenView)
        layout.addView(button("Copy token") {
            val clipboard = getSystemService(ClipboardManager::class.java)
            clipboard?.setPrimaryClip(
                ClipData.newPlainText("NOVA pairing token", CompanionState.token(this))
            )
            Toast.makeText(this, "Token copied", Toast.LENGTH_SHORT).show()
        })
        layout.addView(button("Regenerate token (re-pair NOVA after)") {
            CompanionState.regenerateToken(this)
            refresh()
            Toast.makeText(this, "New token generated", Toast.LENGTH_SHORT).show()
        })

        layout.addView(title("Blocklist (one per line)"))
        layout.addView(body(
            "Apps matching any entry are never read or touched, " +
                "even if NOVA asks. Removing an entry here and in " +
                "NOVA Settings is required to allow that app."
        ))
        blocklistView = EditText(this).apply {
            minLines = 6
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        }
        layout.addView(blocklistView)
        layout.addView(button("Save blocklist") {
            val entries = blocklistView.text.toString()
                .lines().map { it.trim() }.filter { it.isNotEmpty() }
            CompanionState.setBlocklist(this, entries)
            Toast.makeText(this, "Blocklist saved (${entries.size})", Toast.LENGTH_SHORT).show()
        })

        layout.addView(title("Recent companion audit"))
        auditView = body("")
        layout.addView(auditView)

        setContentView(ScrollView(this).apply { addView(layout) })
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    private fun refresh() {
        val accessibilityOn = isAccessibilityEnabled()
        val master = CompanionState.masterOn(this)
        statusView.text =
            "Accessibility service: ${if (accessibilityOn) "ON" else "OFF"}\n" +
                "Companion master switch: ${if (master) "ON" else "OFF"}\n" +
                "NOVA Settings switch: check in NOVA (Settings -> Phone control)\n" +
                if (accessibilityOn && master) {
                    "Bridge listening on 127.0.0.1:8718 (token required)."
                } else {
                    "Phone control is OFF."
                }
        if (masterSwitch.isChecked != master) {
            masterSwitch.isChecked = master
        }
        tokenView.text = CompanionState.token(this)
        val blocklistText = CompanionState.blocklist(this).joinToString("\n")
        if (blocklistView.text.toString() != blocklistText) {
            blocklistView.setText(blocklistText)
        }
        auditView.text = CompanionState.auditTail(this)
    }

    private fun isAccessibilityEnabled(): Boolean {
        val expected = ComponentName(this, NovaAccessibilityService::class.java)
            .flattenToString()
        val enabled = Settings.Secure.getString(
            contentResolver,
            Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES
        ) ?: return false
        return enabled.split(':').any { it.equals(expected, ignoreCase = true) }
    }

    private fun title(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 22f
        setPadding(0, 24, 0, 8)
    }

    private fun body(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 16f
        setPadding(0, 8, 0, 8)
    }

    private fun button(text: String, onClick: () -> Unit): Button =
        Button(this).apply {
            this.text = text
            setOnClickListener { onClick() }
        }
}
