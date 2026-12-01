"""Probe a TMInterface port and report whether the game answers.

Usage:
    python scripts/tmi_probe.py <port> [timeout_seconds]

A game that lost its boot race can accept the TCP connection while its
TMInterface server never services it: the socket connects, but the connect sync
never arrives, and the accept backlog eventually refuses new connections.

The probe acknowledges the connect sync and closes the session, so it can be
used as a readiness check without leaving the game unusable.
"""

import socket
import struct
import sys
import time

MESSAGE_ON_CONNECT_SYNC = 5
MESSAGE_SHUTDOWN = 13


def main():
    port = int(sys.argv[1])
    timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("q", int(timeout * 1000)))
    try:
        sock.connect(("127.0.0.1", port))
    except OSError as exc:
        print(f"port {port}: CONNECT FAILED {exc}", flush=True)
        return 2
    print(f"port {port}: connected, waiting up to {timeout:.0f}s for a message", flush=True)
    try:
        raw = sock.recv(4, socket.MSG_WAITALL)
    except (TimeoutError, socket.timeout):
        print(f"port {port}: TIMEOUT, game did not answer", flush=True)
        sock.close()
        return 1
    if len(raw) < 4:
        print(f"port {port}: socket closed, {len(raw)} bytes", flush=True)
        sock.close()
        return 2
    message_type = struct.unpack("i", raw)[0]
    print(f"port {port}: first message type {message_type}", flush=True)
    if message_type != MESSAGE_ON_CONNECT_SYNC:
        sock.close()
        return 1
    sock.sendall(struct.pack("i", MESSAGE_ON_CONNECT_SYNC))
    time.sleep(0.2)
    try:
        sock.sendall(struct.pack("i", MESSAGE_SHUTDOWN))
        time.sleep(0.3)
    except OSError:
        pass
    sock.close()
    print(f"port {port}: READY, session closed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
