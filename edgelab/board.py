"""Talking to the ESP32-S3 over USB serial (used by the board labs)."""
from __future__ import annotations

import time


def open_port(port: str, baud: int = 115200, wait: float = 2.0):
    import serial  # pyserial

    s = serial.Serial(port, baud, timeout=1)
    time.sleep(wait)                # the board resets when the port opens
    s.reset_input_buffer()
    return s


def command(s, cmd: str, timeout: float = 30.0) -> list[str]:
    """Send one command line and collect reply lines until the board prints END."""
    s.write((cmd + "\n").encode())
    lines, t0 = [], time.time()
    while time.time() - t0 < timeout:
        line = s.readline().decode(errors="replace").strip()
        if line == "END":
            return lines
        if line:
            lines.append(line)
    raise TimeoutError(f"no END after '{cmd}': got {lines}")


def list_ports() -> list[str]:
    from serial.tools import list_ports as lp

    return [p.device for p in lp.comports()]
