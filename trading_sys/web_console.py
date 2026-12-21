"""Async HTTP/1.1 + SSE server for TradingDaemon, Web Console, MCP bridge, and Kill Switch."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent.parent
CONSOLE_HTML_PATH = BASE_DIR / "web" / "console.html"
PRICER_HTML_PATH = BASE_DIR / "option_pricer.html"

HTTP_STATUS_TEXT = {
    200: "OK",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
}


class DaemonHTTPServer:
    """Zero-dependency asyncio HTTP/1.1 + SSE server running on the daemon event loop."""

    def __init__(self, daemon: Any, host: str = "127.0.0.1", port: int = 8787) -> None:
        self.daemon = daemon
        self.host = host
        self.port = port
        self._server: asyncio.AbstractServer | None = None
        self.bound_port: int = port
        self._sse_queues: set[asyncio.Queue[str]] = set()

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        sockets = self._server.sockets or []
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        return self.bound_port

    async def stop(self) -> None:
        for q in list(self._sse_queues):
            await q.put("")  # signal close
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def broadcast_state(self, state_payload: dict[str, Any]) -> None:
        if not self._sse_queues:
            return
        msg = json.dumps(state_payload, ensure_ascii=False)
        for q in list(self._sse_queues):
            try:
                if q.qsize() >= 10:
                    q.get_nowait()
                q.put_nowait(msg)
            except Exception:
                pass

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        reason = HTTP_STATUS_TEXT.get(status, "OK")
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Cache-Control: no-store\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        await writer.drain()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        await self._send_response(writer, status, "application/json; charset=utf-8", body)

    async def _handle_sse(self, writer: asyncio.StreamWriter) -> None:
        headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(headers)
        await writer.drain()

        q: asyncio.Queue[str] = asyncio.Queue(maxsize=16)
        self._sse_queues.add(q)
        try:
            init_payload = json.dumps(await self.daemon.build_state_snapshot(), ensure_ascii=False)
            writer.write(f"data: {init_payload}\n\n".encode("utf-8"))
            await writer.drain()
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=1.5)
                    if msg == "":
                        break
                except asyncio.TimeoutError:
                    msg = json.dumps(await self.daemon.build_state_snapshot(), ensure_ascii=False)
                writer.write(f"data: {msg}\n\n".encode("utf-8"))
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            self._sse_queues.discard(q)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_req_line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            if not raw_req_line:
                return
            req_line = raw_req_line.decode("latin-1").strip()
            parts = req_line.split(" ")
            if len(parts) < 2:
                await self._send_json(writer, 400, {"ok": False, "error": "Malformed HTTP request line"})
                return
            method = parts[0].upper()
            parsed = urlparse(parts[1])
            path = parsed.path

            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=10.0)
                if not line or line in (b"\r\n", b"\n"):
                    break
                decoded = line.decode("latin-1").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0") or "0")
            body_bytes = b""
            if content_len > 0:
                body_bytes = await asyncio.wait_for(reader.readexactly(content_len), timeout=10.0)

            if method == "GET" and path == "/":
                if CONSOLE_HTML_PATH.exists():
                    await self._send_response(
                        writer, 200, "text/html; charset=utf-8", CONSOLE_HTML_PATH.read_bytes()
                    )
                else:
                    await self._send_json(writer, 404, {"ok": False, "error": "console.html not found"})
                return

            if method == "GET" and path == "/pricer":
                if PRICER_HTML_PATH.exists():
                    await self._send_response(
                        writer, 200, "text/html; charset=utf-8", PRICER_HTML_PATH.read_bytes()
                    )
                else:
                    await self._send_json(writer, 404, {"ok": False, "error": "option_pricer.html not found"})
                return

            if method == "GET" and path == "/api/state":
                snap = await self.daemon.build_state_snapshot()
                await self._send_json(writer, 200, snap)
                return

            if method == "GET" and path == "/api/events":
                await self._handle_sse(writer)
                return

            if method == "POST":
                payload: dict[str, Any] = {}
                if body_bytes.strip():
                    try:
                        payload = json.loads(body_bytes.decode("utf-8"))
                    except json.JSONDecodeError as exc:
                        await self._send_json(writer, 400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
                        return

                if path.startswith("/api/tool/"):
                    tool_name = path[len("/api/tool/") :]
                    resp = await self.daemon.dispatch_tool(tool_name, payload)
                    status = 404 if resp.get("result", {}).get("error") == f"UNKNOWN_TOOL:{tool_name}" else 200
                    await self._send_json(writer, status, resp)
                    self.broadcast_state(await self.daemon.build_state_snapshot())
                    return

                if path == "/api/sim/quote":
                    status, resp = await self.daemon.handle_sim_quote(payload)
                    await self._send_json(writer, status, resp)
                    self.broadcast_state(await self.daemon.build_state_snapshot())
                    return

                if path.startswith("/api/emergency/"):
                    ep = path[len("/api/emergency/") :]
                    status, resp = await self.daemon.handle_emergency(ep, payload)
                    await self._send_json(writer, status, resp)
                    self.broadcast_state(await self.daemon.build_state_snapshot())
                    return

            await self._send_json(writer, 404, {"ok": False, "error": f"Route not found: {method} {path}"})
        except Exception as exc:
            try:
                await self._send_json(writer, 500, {"ok": False, "error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
