"""TCP geometry server: accepts LOAD/PING/SHUTDOWN commands from Unity.

Protocol (length-prefixed binary messages):
  Request:  [4 bytes: payload_length LE uint32][payload UTF-8]
  Response: [4 bytes: payload_length LE uint32][1 byte: status 0=OK 1=ERROR][payload bytes]

Commands:
  LOAD <path>   -- tessellate STEP/IGES, return .cadmesh binary
  PING          -- return PONG (health check)
  SHUTDOWN      -- graceful exit
"""

from __future__ import annotations

import io
import logging
import os
import socket
import struct
import sys
import traceback
from pathlib import Path

_log = logging.getLogger(__name__)

_cache: dict[tuple[str, float], bytes] = {}

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9123

STATUS_OK = b"\x00"
STATUS_ERROR = b"\x01"


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly *n* bytes from *sock*, or raise ConnectionError."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def _send_response(sock: socket.socket, status: bytes, payload: bytes) -> None:
    length = 1 + len(payload)
    sock.sendall(struct.pack("<I", length) + status + payload)


def _handle_load(path_str: str) -> bytes:
    """Run the full OCC pipeline and return .cadmesh binary bytes.

    Results are cached by (resolved_path, mtime) so repeat loads of the
    same unmodified file skip all geometry processing.
    """
    from robotics_olp.app.services.model_loader import load_model
    from robotics_olp.config.models import CadConfig
    from robotics_olp.export.unity_format import export_assembly_bytes

    path = Path(path_str.strip())
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    resolved = str(path.resolve())
    mtime = os.path.getmtime(resolved)
    cache_key = (resolved, mtime)

    cached = _cache.get(cache_key)
    if cached is not None:
        _log.info("Cache hit for %s (%d bytes)", path.name, len(cached))
        return cached

    config = CadConfig()
    _log.info("Loading %s ...", path.name)
    assembly = load_model(str(path), config)
    _log.info("Exporting to .cadmesh ...")
    data = export_assembly_bytes(assembly)
    _log.info("Done: %d bytes", len(data))

    _cache[cache_key] = data
    return data


def _handle_command(cmd: str) -> tuple[bytes, bytes]:
    """Parse and execute a command. Returns (status, payload)."""
    parts = cmd.split(maxsplit=1)
    verb = parts[0].upper() if parts else ""

    if verb == "PING":
        return STATUS_OK, b"PONG"

    if verb == "LOAD":
        if len(parts) < 2:
            return STATUS_ERROR, b"LOAD requires a file path"
        data = _handle_load(parts[1])
        return STATUS_OK, data

    if verb == "SHUTDOWN":
        return STATUS_OK, b"BYE"

    return STATUS_ERROR, f"Unknown command: {verb}".encode("utf-8")


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Run the TCP geometry server. Blocks until SHUTDOWN or KeyboardInterrupt."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind((host, port))
    except OSError:
        _log.warning("Port %d busy, using OS-assigned port", port)
        server.bind((host, 0))
    actual_port = server.getsockname()[1]
    server.listen(1)
    _log.info("Geometry server listening on %s:%d", host, actual_port)

    # Signal readiness to parent process via stdout
    print(f"READY {actual_port}", flush=True)

    try:
        while True:
            server.settimeout(1.0)
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue

            _log.info("Client connected from %s", addr)
            conn.settimeout(None)

            try:
                while True:
                    header = _recv_exact(conn, 4)
                    length = struct.unpack("<I", header)[0]
                    payload = _recv_exact(conn, length)
                    cmd = payload.decode("utf-8")
                    _log.debug("Command: %s", cmd[:80])

                    try:
                        status, response = _handle_command(cmd)
                    except Exception:
                        tb = traceback.format_exc()
                        _log.error("Command failed:\n%s", tb)
                        status = STATUS_ERROR
                        response = tb.encode("utf-8")

                    _send_response(conn, status, response)

                    if cmd.strip().upper() == "SHUTDOWN":
                        _log.info("Shutdown requested")
                        conn.close()
                        server.close()
                        return

            except ConnectionError:
                _log.info("Client disconnected")
                conn.close()

    except KeyboardInterrupt:
        _log.info("Interrupted")
    finally:
        server.close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[GeometryServer] %(message)s",
        stream=sys.stderr,
    )

    _log.info("Python: %s (%s)", sys.executable, sys.version.split()[0])

    import argparse
    parser = argparse.ArgumentParser(description="CAD geometry server for Unity")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
