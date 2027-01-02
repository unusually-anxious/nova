package com.nova.companion

import java.security.MessageDigest
import java.time.Instant
import java.time.OffsetDateTime

/**
 * Pure guard logic, mirrored from nova/phone_control.py so the
 * companion enforces the same rules on-device (defense in depth):
 * a compromised or buggy NOVA side still cannot cross these.
 * No Android imports: unit-testable on a plain JVM.
 */
object GuardLogic {

    val ACTIONS = setOf("status", "screen", "tap", "type", "swipe", "open_app", "key")

    /** Keys allowed even when the foreground app is blocked/out of scope,
     *  so control can always escape to Home/Back. They read nothing. */
    val ESCAPE_KEYS = setOf("back", "home", "recents")

    private val PASSWORD_LABEL = Regex(
        """(password|passcode|one[- ]?time|\botp\b|\bpin\b|pin code|verification code|security code|2fa|authenticator code)""",
        RegexOption.IGNORE_CASE
    )

    private val PASSWORD_FIELD_TYPES =
        setOf("password", "pin", "otp", "one-time", "one_time", "passcode")

    /** Substring match either way, case-insensitive (mirrors Python
     *  _matches_any; reverse direction needs >= 4 chars). */
    fun matchesAny(target: String, entries: Collection<String>): String? {
        val t = target.trim().lowercase()
        if (t.isEmpty()) return null
        for (entry in entries) {
            val e = entry.trim().lowercase()
            if (e.isNotEmpty() && (e in t || (t.length >= 4 && t in e))) {
                return entry
            }
        }
        return null
    }

    fun isPasswordLabel(label: String?): Boolean =
        !label.isNullOrBlank() && PASSWORD_LABEL.containsMatchIn(label)

    fun isPasswordFieldType(fieldType: String?): Boolean =
        fieldType?.trim()?.lowercase() in PASSWORD_FIELD_TYPES

    /** Session expiry from the guard payload; null/unparseable = expired. */
    fun sessionValid(expiresAtIso: String?, now: Instant = Instant.now()): Boolean {
        if (expiresAtIso.isNullOrBlank()) return false
        // NOVA sends Python isoformat UTC ("...+00:00"); also accept Z.
        val parsed = try {
            Instant.parse(expiresAtIso)
        } catch (e: Exception) {
            try {
                OffsetDateTime.parse(expiresAtIso).toInstant()
            } catch (e2: Exception) {
                return false
            }
        }
        return parsed.isAfter(now)
    }

    /** Constant-time token comparison. Empty configured token never matches. */
    fun tokenMatches(provided: String?, configured: String): Boolean {
        if (provided.isNullOrEmpty() || configured.isEmpty()) return false
        return MessageDigest.isEqual(
            provided.toByteArray(Charsets.UTF_8),
            configured.toByteArray(Charsets.UTF_8)
        )
    }
}
