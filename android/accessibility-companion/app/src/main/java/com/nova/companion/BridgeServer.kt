package com.nova.companion

import android.content.Context
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import kotlin.concurrent.thread

/**
 * Hand-rolled localhost HTTP bridge. Binds 127.0.0.1 ONLY (never a
 * wildcard/LAN address), one endpoint: POST /action with header
 * X-Nova-Token and JSON body {"action","params","guard"} per
 * docs/PHONE_CONTROL.md. No external HTTP dependency.
 */
class BridgeServer(
    private val context: Context,
    private val handler: (action: String, params: JSONObject, guard: JSONObject) -> JSONObject
) {
    companion object {
        const val PORT = 8718
        private const val MAX_BODY_BYTES = 64 * 1024
        private const val MAX_HEADER_LINES = 64
    }

    @Volatile
    private var running = false
    private var serverSocket: ServerSocket? = null

    fun start() {
        if (running) return
        running = true
        thread(name = "nova-bridge", isDaemon = true) {
            try {
                // Loopback bind is the security boundary: other devices
                // on the network cannot reach this socket at all.
                val socket = ServerSocket(PORT, 8, InetAddress.getByName("127.0.0.1"))
                serverSocket = socket
                while (running) {
                    val client = try {
                        socket.accept()
                    } catch (e: Exception) {
                        break
                    }
                    thread(name = "nova-bridge-client", isDaemon = true) {
                        handle(client)
                    }
                }
            } catch (e: Exception) {
                CompanionState.audit(context, "bridge", "server_failed ${e.javaClass.simpleName}")
            } finally {
                running = false
            }
        }
    }

    fun stop() {
        running = false
        try {
            serverSocket?.close()
        } catch (e: Exception) {
            // Already closed.
        }
        serverSocket = null
    }

    private fun handle(client: Socket) {
        client.use { socket ->
            socket.soTimeout = 10_000
            val input = BufferedInputStream(socket.getInputStream())
            fun readLine(): String? {
                val buf = ByteArrayOutputStream()
                while (true) {
                    val b = input.read()
                    if (b < 0) return if (buf.size() == 0) null else buf.toString("UTF-8").trimEnd('\r')
                    if (b == '\n'.code) return buf.toString("UTF-8").trimEnd('\r')
                    buf.write(b)
                    if (buf.size() > 8192) return null
                }
            }
            val requestLine = readLine() ?: return
            val parts = requestLine.split(" ")
            if (parts.size < 2 || parts[0] != "POST" || parts[1] != "/action") {
                respond(socket, 404, errorJson("not found"))
                return
            }
            var contentLength = -1
            var providedToken: String? = null
            var lines = 0
            while (true) {
                val line = readLine() ?: break
                if (line.isEmpty()) break
                if (++lines > MAX_HEADER_LINES) {
                    respond(socket, 400, errorJson("too many headers"))
                    return
                }
                val idx = line.indexOf(':')
                if (idx <= 0) continue
                val name = line.substring(0, idx).trim().lowercase()
                val value = line.substring(idx + 1).trim()
                when (name) {
                    "content-length" -> contentLength = value.toIntOrNull() ?: -1
                    "x-nova-token" -> providedToken = value
                }
            }
            if (!GuardLogic.tokenMatches(providedToken, CompanionState.token(context))) {
                CompanionState.audit(context, "bridge", "refused bad_token")
                respond(socket, 401, errorJson("unauthorized"))
                return
            }
            if (contentLength < 0 || contentLength > MAX_BODY_BYTES) {
                respond(socket, 413, errorJson("body too large or missing"))
                return
            }
            val bodyBytes = ByteArray(contentLength)
            var read = 0
            while (read < contentLength) {
                val n = input.read(bodyBytes, read, contentLength - read)
                if (n < 0) break
                read += n
            }
            val payload = try {
                JSONObject(String(bodyBytes, 0, read, Charsets.UTF_8))
            } catch (e: Exception) {
                respond(socket, 400, errorJson("invalid JSON"))
                return
            }
            val action = payload.optString("action")
            if (action !in GuardLogic.ACTIONS) {
                respond(socket, 200, errorJson("unknown action"))
                return
            }
            val params = payload.optJSONObject("params") ?: JSONObject()
            val guard = payload.optJSONObject("guard") ?: JSONObject()
            val result = try {
                handler(action, params, guard)
            } catch (e: Exception) {
                CompanionState.audit(context, action, "error ${e.javaClass.simpleName}")
                errorJson("companion error: ${e.javaClass.simpleName}")
            }
            respond(socket, 200, result)
        }
    }

    private fun errorJson(message: String): JSONObject =
        JSONObject().put("ok", false).put("error", message)

    private fun respond(socket: Socket, status: Int, body: JSONObject) {
        val bytes = body.toString().toByteArray(Charsets.UTF_8)
        val head = "HTTP/1.1 $status ${if (status == 200) "OK" else "Error"}\r\n" +
            "Content-Type: application/json\r\n" +
            "Content-Length: ${bytes.size}\r\n" +
            "Connection: close\r\n\r\n"
        val out = socket.getOutputStream()
        out.write(head.toByteArray(Charsets.UTF_8))
        out.write(bytes)
        out.flush()
    }
}
