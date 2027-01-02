package com.nova.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.Instant

class GuardLogicTest {

    @Test
    fun blocklistSubstringEitherWay() {
        assertEquals("bank", GuardLogic.matchesAny("com.example.bankapp", listOf("bank")))
        assertEquals("com.chase", GuardLogic.matchesAny("com.chase", listOf("com.chase")))
        assertNull(GuardLogic.matchesAny("com.example.notes", listOf("bank", "com.chase")))
        // Reverse direction needs >= 4 chars: "com" must not match all.
        assertNull(GuardLogic.matchesAny("com", listOf("com.chase")))
        assertNull(GuardLogic.matchesAny("", listOf("bank")))
    }

    @Test
    fun passwordLabelsAndFieldTypes() {
        assertTrue(GuardLogic.isPasswordLabel("Enter password"))
        assertTrue(GuardLogic.isPasswordLabel("One-time code"))
        assertTrue(GuardLogic.isPasswordLabel("PIN"))
        assertFalse(GuardLogic.isPasswordLabel("Search notes"))
        assertFalse(GuardLogic.isPasswordLabel(null))
        assertTrue(GuardLogic.isPasswordFieldType("password"))
        assertTrue(GuardLogic.isPasswordFieldType(" OTP "))
        assertFalse(GuardLogic.isPasswordFieldType("text"))
    }

    @Test
    fun sessionExpiry() {
        val now = Instant.parse("2027-01-02T12:00:00Z")
        assertTrue(GuardLogic.sessionValid("2027-01-02T12:30:00Z", now))
        // NOVA Python isoformat UTC offset form must parse too.
        assertTrue(GuardLogic.sessionValid("2027-01-02T12:30:00+00:00", now))
        assertFalse(GuardLogic.sessionValid("2027-01-02T11:30:00Z", now))
        assertFalse(GuardLogic.sessionValid(null, now))
        assertFalse(GuardLogic.sessionValid("not-a-date", now))
    }

    @Test
    fun tokenComparison() {
        assertTrue(GuardLogic.tokenMatches("abc123", "abc123"))
        assertFalse(GuardLogic.tokenMatches("abc124", "abc123"))
        assertFalse(GuardLogic.tokenMatches(null, "abc123"))
        assertFalse(GuardLogic.tokenMatches("abc123", ""))
        assertFalse(GuardLogic.tokenMatches("", ""))
    }
}
