"""Host UART for the assembled glasses: 115200 8N1, read only.

Temporary firmware already streams quality and raw samples. This module
does not write a start command. Listing uses pyserial on Windows, macOS,
and Linux.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

BAUD_RATE = 115200


@dataclass(frozen=True)
class PortInfo:
    device: str
    description: str


def serial_settings() -> dict[str, int | str | float]:
    return {
        "baudrate": BAUD_RATE,
        "bytesize": 8,
        "parity": "N",
        "stopbits": 1,
        "timeout": 0.05,
    }


def sort_ports(ports: list[PortInfo]) -> list[PortInfo]:
    """Prefer USB / COM names over motherboard serial ports."""

    def rank(port: PortInfo) -> tuple[int, str]:
        name = port.device.lower()
        preferred = "usb" in name or "acm" in name or name.startswith("com")
        return (0 if preferred else 1, name)

    return sorted(ports, key=rank)


def list_serial_ports() -> list[PortInfo]:
    try:
        from serial.tools import list_ports
    except ImportError as exc:
        raise ImportError("缺少 pyserial。请执行：pip install -r requirements.txt") from exc
    found: list[PortInfo] = []
    for item in list_ports.comports():
        device = str(getattr(item, "device", "") or "")
        if not device:
            continue
        description = str(getattr(item, "description", "") or "")
        found.append(PortInfo(device=device, description=description))
    return sort_ports(found)


def explain_open_error(port: str, exc: BaseException) -> str:
    text = f"{type(exc).__name__} {exc}".lower()
    denied = (
        isinstance(exc, PermissionError)
        or "permission" in text
        or "access is denied" in text
        or "errno 13" in text
    )
    if denied:
        return f"没有权限打开 {port}。请关闭正在占用它的程序后再试。"
    if "busy" in text or "errno 16" in text:
        return f"串口 {port} 正被其他程序占用。"
    missing = (
        isinstance(exc, FileNotFoundError)
        or "filenotfound" in text
        or "no such file" in text
        or "cannot find the file" in text
        or "errno 2" in text
    )
    if missing:
        return f"找不到串口 {port}。"
    return f"无法打开串口 {port}。"


def open_serial(port: str) -> Any:
    import serial

    settings = serial_settings()
    return serial.Serial(
        port=port,
        baudrate=int(settings["baudrate"]),
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=float(settings["timeout"]),
        xonxoff=False,
        rtscts=False,
        dsrdtr=False,
    )


class SerialLink:
    """Read bytes on a background thread. The callback must not touch the UI."""

    def __init__(self, on_bytes: Callable[[bytes], None], on_error: Callable[[str], None]) -> None:
        self._on_bytes = on_bytes
        self._on_error = on_error
        self._ser: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def open(self, port: str, opener: Callable[[str], Any] | None = None) -> None:
        if self.running:
            raise RuntimeError("串口已经打开")
        open_port = opener or open_serial
        self._stop.clear()
        self._ser = open_port(port)

    def start_reading(self) -> None:
        if self._ser is None:
            raise RuntimeError("串口还没有打开")
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="eeg-serial", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        ser = self._ser
        self._ser = None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._thread = None

    def _run(self) -> None:
        ser = self._ser
        try:
            while not self._stop.is_set():
                if ser is None:
                    break
                try:
                    data = ser.read(8192)
                except Exception as exc:
                    if not self._stop.is_set():
                        print(f"串口读取中断：{exc}", file=sys.stderr)
                        self._on_error("串口读取中断，请重新连接。")
                    break
                if data:
                    self._on_bytes(bytes(data))
        finally:
            if ser is not None and not self._stop.is_set():
                try:
                    ser.close()
                except Exception:
                    pass
