package com.nova.companion

import android.content.Context
import android.content.SharedPreferences
import java.io.File
import java.security.SecureRandom
import java.time.Instant

/**
 * On-device state: master switch (default OFF), pairing token
 * (generated on device, shown in the app for pairing into NOVA
 * Settings, never logged), editable blocklist seeded with the same
 * defaults as nova/phone_control.py, and a capped local audit log.
 */
object CompanionState {

    private const val PREFS = "nova_companion"
    private const val KEY_MASTER = "master_on"
    private const val KEY_TOKEN = "token"
    private const val KEY_BLOCKLIST = "blocklist"
    private const val AUDIT_FILE = "audit.log"
    private const val AUDIT_MAX_BYTES = 256 * 1024

    /** Mirror of DEFAULT_BLOCKLIST in nova/phone_control.py. */
    val DEFAULT_BLOCKLIST: List<String> = listOf(
        "bank", "banking", "chase", "wellsfargo", "bankofamerica",
        "paypal", "venmo", "cashapp", "zelle", "coinbase", "binance",
        "robinhood", "fidelity", "schwab", "vanguard", "etrade",
        "creditkarma", "mint.com", "wallet",
        "com.chase", "com.bankofamerica", "com.wellsfargo", "com.paypal",
        "com.venmo", "com.squareup.cash",
        "com.google.android.apps.authenticator2", "com.authy",
        "com.onepassword", "com.lastpass", "bitwarden", "authenticator",
        "password manager", "keepass", "dashlane", "nordpass",
        "com.android.settings"
    )

    private fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    fun masterOn(context: Context): Boolean =
        prefs(context).getBoolean(KEY_MASTER, false)

    fun setMasterOn(context: Context, on: Boolean) {
        prefs(context).edit().putBoolean(KEY_MASTER, on).apply()
        audit(context, "master_switch", if (on) "on" else "off")
    }

    /** Pairing token, generated once on first read. Treat like a password. */
    fun token(context: Context): String {
        val existing = prefs(context).getString(KEY_TOKEN, null)
        if (!existing.isNullOrEmpty()) return existing
        return regenerateToken(context)
    }

    fun regenerateToken(context: Context): String {
        val bytes = ByteArray(32)
        SecureRandom().nextBytes(bytes)
        val token = bytes.joinToString("") { "%02x".format(it) }
        prefs(context).edit().putString(KEY_TOKEN, token).apply()
        audit(context, "token", "regenerated")
        return token
    }

    fun blocklist(context: Context): List<String> {
        val stored = prefs(context).getString(KEY_BLOCKLIST, null)
            ?: return DEFAULT_BLOCKLIST
        return stored.lines().map { it.trim() }.filter { it.isNotEmpty() }
    }

    fun setBlocklist(context: Context, entries: List<String>) {
        prefs(context).edit()
            .putString(KEY_BLOCKLIST, entries.joinToString("\n"))
            .apply()
        audit(context, "blocklist", "entries=${entries.size}")
    }

    /** Append one audit line. Callers pass redacted detail only:
     *  never typed text content, never the token. */
    fun audit(context: Context, action: String, detail: String) {
        try {
            val file = File(context.filesDir, AUDIT_FILE)
            if (file.exists() && file.length() > AUDIT_MAX_BYTES) {
                val tail = file.readText().takeLast(AUDIT_MAX_BYTES / 2)
                file.writeText(tail)
            }
            file.appendText("${Instant.now()} $action $detail\n")
        } catch (e: Exception) {
            // Audit must never crash the bridge; NOVA-side audit is primary.
        }
    }

    fun auditTail(context: Context, maxLines: Int = 30): String {
        return try {
            val file = File(context.filesDir, AUDIT_FILE)
            if (!file.exists()) "(no actions yet)"
            else file.readLines().takeLast(maxLines).joinToString("\n")
        } catch (e: Exception) {
            "(audit unavailable)"
        }
    }
}
