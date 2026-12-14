#!/usr/bin/env python3
import argparse
import json
import os
import re
import select
import sys
import termios
import tty
from datetime import datetime

OUT_FILE = "readings.jsonl"


def detect_serial_port() -> str:
    """Pick the 40-pin header UART across Raspberry Pi 4 and CM5/Pi 5."""
    env_port = os.environ.get("DUVCON_PORT")
    if env_port:
        return env_port
    # On CM5/Pi 5, /dev/serial0 points to the debug JST header (/dev/ttyAMA10),
    # while GPIO 14/15 (Pins 8/10) is /dev/ttyAMA0.
    if os.path.exists("/dev/serial0"):
        resolved = os.path.realpath("/dev/serial0")
        if resolved.endswith("ttyAMA10") and os.path.exists("/dev/ttyAMA0"):
            return "/dev/ttyAMA0"
        return "/dev/serial0"
    if os.path.exists("/dev/ttyAMA0"):
        return "/dev/ttyAMA0"
    return "/dev/serial0"


PORT = detect_serial_port()


def open_serial_9600(port: str) -> int:
    fd = os.open(port, os.O_RDONLY | os.O_NOCTTY)
    tty.setraw(fd)
    attrs = termios.tcgetattr(fd)
    # 8N1, enable receiver, ignore modem control lines
    attrs[2] = (
        (attrs[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS))
        | termios.CS8
        | termios.CREAD
        | termios.CLOCAL
    )
    attrs[4] = termios.B9600
    attrs[5] = termios.B9600
    attrs[6][termios.VMIN] = 1
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIFLUSH)
    return fd


def parse_slip(lines: list[str]) -> dict | None:
    record: dict[str, object] = {}

    for raw in lines:
        line = raw.strip()
        if not line or set(line) == {"-"}:
            continue
        if line in ("DUVCON INSTRUMENTS", "SIGNATURE"):
            continue

        if m := re.match(r"^DATE\s*[-:=]\s*(.+)$", line, re.I):
            record["date"] = m.group(1).strip()
        elif m := re.match(r"^TIME\s*[-:=]\s*(.+)$", line, re.I):
            record["time"] = m.group(1).strip()
        elif m := re.match(r"^STORAGE\s*NO\.?\s*[-:=]\s*(.+)$", line, re.I):
            record["storage_no"] = m.group(1).strip()
        elif m := re.match(r"^LOT\s*NO\.?\s*[-:=]\s*(.+)$", line, re.I):
            record["lot_no"] = m.group(1).strip()
        elif m := re.match(r"^TEMPERATURE\s*[-:=]\s*([-+]?\d+(?:\.\d+)?)\s*([CF]?)$", line, re.I):
            record["temperature_c"] = float(m.group(1))
        elif m := re.match(r"^MOISTURE\s*[-:=]\s*([-+]?\d+(?:\.\d+)?)\s*%?$", line, re.I):
            record["moisture_pct"] = float(m.group(1))
        elif "=" in line:
            k, v = line.split("=", 1)
            key = re.sub(r"[^a-z0-9]+", "_", k.strip().lower()).strip("_")
            record[key] = v.strip()
        elif "commodity" not in record:
            parts = re.split(r"\s{2,}", line, maxsplit=1)
            record["commodity"] = parts[0].strip()
            if len(parts) > 1:
                record["variety"] = parts[1].strip()

    if not record:
        return None

    # Add ISO-8601 meter_timestamp if date & time both parsed cleanly
    if "date" in record and "time" in record:
        try:
            dt = datetime.strptime(f"{record['date']} {record['time']}", "%d/%m/%Y %H:%M:%S")
            record["meter_timestamp"] = dt.isoformat()
        except ValueError:
            pass

    record["received_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Read Duvcon moisture slips from UART and emit JSON.")
    parser.add_argument("--port", default=PORT, help=f"Serial port path (default: {PORT})")
    parser.add_argument("--out", default=OUT_FILE, help=f"JSONL log path (default: {OUT_FILE})")
    args = parser.parse_args()

    fd = open_serial_9600(args.port)
    print(f"Listening on {args.port} (9600 8N1)... Press Print on the meter.", file=sys.stderr)

    buf = b""
    slip_lines: list[str] = []

    def flush_slip() -> None:
        nonlocal slip_lines
        if not slip_lines:
            return
        parsed = parse_slip(slip_lines)
        slip_lines = []
        if parsed and ("moisture_pct" in parsed or "temperature_c" in parsed or "date" in parsed):
            out = json.dumps(parsed)
            print(out, flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(out + "\n")

    try:
        while True:
            # 1.0s idle timeout flushes a slip even if SIGNATURE/dashes weren't seen
            readable, _, _ = select.select([fd], [], [], 1.0)
            if not readable:
                flush_slip()
                continue

            chunk = os.read(fd, 512)
            if not chunk:
                continue
            buf += chunk

            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                text = raw_line.decode("ascii", errors="replace").replace("\r", "").strip()
                if not text:
                    continue
                if text == "SIGNATURE" or set(text) == {"-"}:
                    flush_slip()
                else:
                    slip_lines.append(text)
    except KeyboardInterrupt:
        flush_slip()
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
