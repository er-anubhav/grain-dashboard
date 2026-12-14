#!/usr/bin/env python3
"""Pure-stdlib ESC/POS receipt printer script for the Everycom EC-58 (58mm).

Supports:
  - Direct USB printer device (/dev/usb/lp0)
  - USB-Serial / RS-232 / Bluetooth RFCOMM (/dev/ttyUSB0, /dev/rfcomm0)
  - Piping raw ESC/POS bytes to CUPS (`--raw-stdout | lp -o raw -d <printer>`)
  - Printing test slips, custom text, or Duvcon moisture meter JSON readings
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os
import select
import subprocess
import sys
import termios
import time
from typing import Any

LINE_WIDTH = 32  # 58mm thermal paper, Font A (384 dots / 12px = 32 chars)

# Standard ESC/POS command bytes
ESC = b"\x1b"
GS = b"\x1d"

CMD_INIT = ESC + b"@"
CMD_ALIGN_LEFT = ESC + b"a\x00"
CMD_ALIGN_CENTER = ESC + b"a\x01"
CMD_ALIGN_RIGHT = ESC + b"a\x02"
CMD_BOLD_ON = ESC + b"E\x01"
CMD_BOLD_OFF = ESC + b"E\x00"
CMD_SIZE_NORMAL = GS + b"!\x00"
CMD_SIZE_DOUBLE_H = GS + b"!\x01"
CMD_SIZE_DOUBLE_W = GS + b"!\x10"
CMD_SIZE_DOUBLE_WH = GS + b"!\x11"
CMD_CUT_PARTIAL = GS + b"V\x42\x00"

BAUD_MAP = {
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
}

ASCII_REPLACEMENTS = str.maketrans(
    {
        "\u00b0": " ",  # degree sign -> space (e.g., "29.3 C")
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
    }
)


def sanitize_ascii(text: str) -> str:
    """Convert text to safe printable ASCII for default EC-58 code pages."""
    cleaned = text.translate(ASCII_REPLACEMENTS)
    return cleaned.encode("ascii", errors="replace").decode("ascii")


def cmd_feed_lines(lines: int) -> bytes:
    """Feed N lines forward so the receipt clears the manual tear bar."""
    n = max(0, min(255, lines))
    return ESC + b"d" + bytes([n])


def format_kv_line(label: str, value: str, width: int = LINE_WIDTH) -> str:
    """Format a key/value row right-aligned within `width` columns."""
    clean_label = sanitize_ascii(label).strip()
    clean_value = sanitize_ascii(value).strip()
    spaces = width - len(clean_label) - len(clean_value)
    if spaces >= 1:
        return f"{clean_label}{' ' * spaces}{clean_value}"
    return f"{clean_label} {clean_value}"[:width]


def wrap_line(text: str, width: int = LINE_WIDTH) -> list[str]:
    """Wrap text cleanly to `width` columns."""
    clean = sanitize_ascii(text)
    if not clean:
        return [""]
    lines: list[str] = []
    for raw_line in clean.splitlines():
        if len(raw_line) <= width:
            lines.append(raw_line)
            continue
        while len(raw_line) > width:
            split_at = raw_line.rfind(" ", 0, width + 1)
            if split_at <= 0:
                split_at = width
            lines.append(raw_line[:split_at].rstrip())
            raw_line = raw_line[split_at:].lstrip()
        if raw_line:
            lines.append(raw_line)
    return lines


def _configure_serial(fd: int, baud: int) -> None:
    """Configure a /dev/tty* device for raw 8N1 ESC/POS output."""
    if baud not in BAUD_MAP:
        supported = ", ".join(str(b) for b in sorted(BAUD_MAP))
        raise ValueError(f"Unsupported baud rate {baud}. Choose from: {supported}")
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0  # iflag
    attrs[1] = 0  # oflag
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0  # lflag
    baud_flag = BAUD_MAP[baud]
    attrs[4] = baud_flag  # ispeed
    attrs[5] = baud_flag  # ospeed
    termios.tcsetattr(fd, termios.TCSANOW, attrs)


def detect_printer_device() -> str | None:
    """Return the first likely EC-58 device path, if present."""
    candidates: list[str] = []
    candidates.extend(sorted(glob.glob("/dev/usb/lp*")))
    candidates.extend(sorted(glob.glob("/dev/rfcomm*")))
    candidates.extend(sorted(glob.glob("/dev/ttyUSB*")))
    candidates.extend(sorted(glob.glob("/dev/ttyACM*")))
    return candidates[0] if candidates else None


class EscPosPrinter:
    """Writes raw ESC/POS payloads to a device node, CUPS queue, or stdout."""

    def __init__(
        self,
        device: str | None = None,
        baud: int = 9600,
        raw_stdout: bool = False,
        cups_printer: str | None = None,
    ) -> None:
        self.device = device
        self.baud = baud
        self.raw_stdout = raw_stdout
        self.cups_printer = cups_printer

    def send(self, payload: bytes, plain_text: str | None = None) -> None:
        if self.raw_stdout:
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()
            return

        if self.cups_printer:
            text_payload = plain_text if plain_text is not None else payload_to_plain_text(payload)
            subprocess.run(
                ["lp", "-d", self.cups_printer],
                input=text_payload.encode("ascii", errors="replace"),
                check=True,
                stdout=subprocess.DEVNULL,
            )
            return

        target = self.device or detect_printer_device()
        if not target:
            raise FileNotFoundError(
                "No printer device found (/dev/usb/lp*, /dev/ttyUSB*, /dev/rfcomm*). "
                "Plug in the EC-58 and check `ls -l /dev/usb/lp*` or pass `--device`."
            )

        is_tty = os.path.basename(target).startswith(("tty", "rfcomm"))
        fd = os.open(target, os.O_WRONLY | os.O_NOCTTY)
        try:
            if is_tty and os.isatty(fd):
                _configure_serial(fd, self.baud)
            view = memoryview(payload)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
        finally:
            os.close(fd)


def build_test_receipt(feed: int = 4, cut: bool = False) -> bytes:
    """Build a 58mm test receipt verifying alignment, bold, size, and 32-col width."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rule = "-" * LINE_WIDTH
    ruler = "12345678901234567890123456789012"

    parts = [
        CMD_INIT,
        CMD_ALIGN_CENTER,
        CMD_BOLD_ON,
        CMD_SIZE_DOUBLE_H,
        b"EVERYCOM EC-58\n",
        CMD_SIZE_NORMAL,
        CMD_BOLD_OFF,
        b"58mm ESC/POS Printer Test\n",
        f"{rule}\n".encode("ascii"),
        CMD_ALIGN_LEFT,
        f"{format_kv_line('Paper Width:', '58mm (32 cols)')}\n".encode("ascii"),
        f"{format_kv_line('Timestamp:', now)}\n".encode("ascii"),
        b"Column ruler (32 chars):\n",
        f"{ruler}\n".encode("ascii"),
        CMD_BOLD_ON,
        b"Bold text check: OK\n",
        CMD_BOLD_OFF,
        CMD_ALIGN_CENTER,
        f"{rule}\n".encode("ascii"),
        b"Printer Ready!\n",
        cmd_feed_lines(feed),
    ]
    if cut:
        parts.append(CMD_CUT_PARTIAL)
    return b"".join(parts)


def build_text_receipt(text: str, feed: int = 4, cut: bool = False) -> bytes:
    """Build a plain-text receipt wrapped to 32 columns."""
    lines = wrap_line(text, LINE_WIDTH)
    body = ("\n".join(lines) + "\n").encode("ascii")
    parts = [
        CMD_INIT,
        CMD_ALIGN_LEFT,
        CMD_SIZE_NORMAL,
        body,
        cmd_feed_lines(feed),
    ]
    if cut:
        parts.append(CMD_CUT_PARTIAL)
    return b"".join(parts)


def build_duvcon_receipt(
    reading: dict[str, Any],
    feed: int = 4,
    cut: bool = False,
) -> bytes:
    """Format a JSON reading from duvcon_to_json.py for 58mm thermal paper."""
    rule = "-" * LINE_WIDTH

    date_str = str(reading.get("date") or "-")
    time_str = str(reading.get("time") or "-")
    storage_no = str(reading.get("storage_no") or "-")
    lot_no = str(reading.get("lot_no") or "-")
    commodity = str(reading.get("commodity") or "-")
    variety = str(reading.get("variety") or "")

    temp_val = reading.get("temperature_c")
    temp_str = f"{temp_val:.1f} C" if isinstance(temp_val, (int, float)) else "-"

    moist_val = reading.get("moisture_pct")
    moist_str = f"{moist_val:.1f} %" if isinstance(moist_val, (int, float)) else "-"

    commodity_line = f"{commodity}  {variety}".strip()

    known_keys = {
        "date",
        "time",
        "storage_no",
        "lot_no",
        "commodity",
        "variety",
        "temperature_c",
        "moisture_pct",
        "meter_timestamp",
        "received_at",
    }
    extra_lines: list[bytes] = []
    for k, v in reading.items():
        if k in known_keys or v in (None, ""):
            continue
        label = f"{k.replace('_', ' ').upper()}:"
        extra_lines.append(f"{format_kv_line(label, str(v))}\n".encode("ascii"))

    parts = [
        CMD_INIT,
        CMD_ALIGN_CENTER,
        CMD_BOLD_ON,
        b"DUVCON INSTRUMENTS\n",
        CMD_BOLD_OFF,
        b"MOISTURE TEST SLIP\n",
        f"{rule}\n".encode("ascii"),
        CMD_ALIGN_LEFT,
        f"{format_kv_line('DATE:', date_str)}\n".encode("ascii"),
        f"{format_kv_line('TIME:', time_str)}\n".encode("ascii"),
        f"{format_kv_line('STORAGE NO.:', storage_no)}\n".encode("ascii"),
        f"{format_kv_line('LOT NO.:', lot_no)}\n".encode("ascii"),
        *extra_lines,
        f"{rule}\n".encode("ascii"),
        CMD_BOLD_ON,
        f"{sanitize_ascii(commodity_line)[:LINE_WIDTH]}\n".encode("ascii"),
        CMD_BOLD_OFF,
        f"{format_kv_line('TEMPERATURE:', temp_str)}\n".encode("ascii"),
        CMD_BOLD_ON,
        CMD_SIZE_DOUBLE_H,
        f"{format_kv_line('MOISTURE:', moist_str)}\n".encode("ascii"),
        CMD_SIZE_NORMAL,
        CMD_BOLD_OFF,
        f"{rule}\n".encode("ascii"),
        b"\n",
        b"SIGNATURE: _____________________\n",
        cmd_feed_lines(feed),
    ]
    if cut:
        parts.append(CMD_CUT_PARTIAL)
    return b"".join(parts)


def payload_to_plain_text(payload: bytes) -> str:
    """Strip ESC/POS control sequences to plain 32-column ASCII text."""
    text_chars: list[str] = []
    i = 0
    n = len(payload)
    while i < n:
        b = payload[i]
        if b == 0x1B:  # ESC
            if i + 1 < n and payload[i + 1 : i + 2] == b"d" and i + 2 < n:
                lines = payload[i + 2]
                text_chars.append("\n" * lines)
                i += 3
            elif i + 1 < n and payload[i + 1 : i + 2] in (b"a", b"E"):
                i += 3
            else:
                i += 2
        elif b == 0x1D:  # GS
            if i + 1 < n and payload[i + 1 : i + 2] == b"V":
                i += 4 if i + 2 < n and payload[i + 2] == 0x42 else 3
            else:
                i += 3
        else:
            text_chars.append(chr(b))
            i += 1
    return "".join(text_chars)


def preview_payload(payload: bytes) -> None:
    """Print a readable 32-column preview of an ESC/POS payload (for --dry-run)."""
    preview = payload_to_plain_text(payload)
    border = "+" + "-" * LINE_WIDTH + "+"
    print(border)
    for line in preview.splitlines():
        print(f"|{line:<{LINE_WIDTH}}|")
    print(border)


def dispatch_payload(
    payload: bytes,
    printer: EscPosPrinter,
    dry_run: bool,
) -> None:
    if dry_run:
        preview_payload(payload)
    else:
        printer.send(payload)


def follow_jsonl(
    path: str,
    printer: EscPosPrinter,
    feed: int,
    cut: bool,
    dry_run: bool,
    from_start: bool,
) -> None:
    """Tail a JSONL file and print each newly appended Duvcon reading."""
    while not os.path.exists(path):
        print(f"Waiting for {path} to be created...", file=sys.stderr)
        time.sleep(1.0)

    with open(path, "r", encoding="utf-8") as fh:
        if not from_start:
            fh.seek(0, os.SEEK_END)
        inode = os.fstat(fh.fileno()).st_ino
        print(f"Watching {path} for new readings (Ctrl+C to stop)...", file=sys.stderr)

        while True:
            line = fh.readline()
            if line:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    reading = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    print(f"Skipping invalid JSON line: {exc}", file=sys.stderr)
                    continue
                if not is_valid_reading(reading):
                    continue
                payload = build_duvcon_receipt(reading, feed=feed, cut=cut)
                dispatch_payload(payload, printer, dry_run)
                continue

            try:
                stat = os.stat(path)
                if stat.st_ino != inode or stat.st_size < fh.tell():
                    fh.close()
                    fh = open(path, "r", encoding="utf-8")
                    inode = os.fstat(fh.fileno()).st_ino
            except FileNotFoundError:
                pass
            time.sleep(0.25)


READING_KEYS = {
    "moisture_pct",
    "temperature_c",
    "commodity",
    "date",
    "time",
    "storage_no",
    "lot_no",
}


def is_valid_reading(obj: Any) -> bool:
    """Return True only when obj is a non-empty reading dict with meter data."""
    return isinstance(obj, dict) and any(obj.get(k) not in (None, "") for k in READING_KEYS)


def _extract_json_objects(text: str) -> tuple[list[str], str]:
    """Extract complete {...} JSON object strings, returning (objects, remainder)."""
    objects: list[str] = []
    depth = 0
    in_string = False
    escape = False
    start_idx: int | None = None
    last_end = 0

    for i, ch in enumerate(text):
        if start_idx is None:
            if ch == "{":
                start_idx = i
                depth = 1
                in_string = False
                escape = False
            continue

        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                objects.append(text[start_idx : i + 1])
                start_idx = None
                last_end = i + 1

    remainder = text[start_idx:] if start_idx is not None else text[last_end:]
    return objects, remainder


def iter_settled_json_objects(settle_seconds: float = 0.5) -> Any:
    """Read stdin {...} objects and yield after `settle_seconds` of quiet post-end."""
    fd = sys.stdin.fileno()
    raw_buf = b""
    ready_objects: list[dict[str, Any]] = []
    last_event: float | None = None
    eof = False

    while True:
        timeout: float | None = None
        if last_event is not None:
            elapsed = time.monotonic() - last_event
            timeout = max(0.0, settle_seconds - elapsed)

        readable, _, _ = select.select([fd], [], [], timeout) if not eof else ([], [], [])
        if readable:
            chunk = os.read(fd, 4096)
            if not chunk:
                eof = True
            else:
                raw_buf += chunk
                last_event = time.monotonic()
                text = raw_buf.decode("utf-8", errors="replace")
                found, remainder = _extract_json_objects(text)
                raw_buf = remainder.encode("utf-8")
                for raw_obj in found:
                    try:
                        parsed = json.loads(raw_obj)
                    except json.JSONDecodeError as exc:
                        print(f"Skipping invalid JSON object: {exc}", file=sys.stderr)
                        continue
                    if is_valid_reading(parsed):
                        ready_objects.append(parsed)
                    else:
                        print("Skipping empty/non-reading JSON object.", file=sys.stderr)
                continue

        # Either settle window elapsed after JSON end, or EOF reached
        if ready_objects:
            for obj in ready_objects:
                yield obj
            ready_objects.clear()
        last_event = None
        if eof:
            break


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print receipts on an Everycom EC-58 thermal printer (pure stdlib)."
    )
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--test", action="store_true", help="Print a 58mm test receipt")
    mode.add_argument("--text", type=str, help="Print a plain-text message")
    mode.add_argument(
        "--json",
        action="store_true",
        help="Read Duvcon JSON line(s) from stdin (default when piped)",
    )
    mode.add_argument(
        "--follow",
        metavar="JSONL_PATH",
        help="Tail a readings.jsonl file and auto-print new readings",
    )

    parser.add_argument(
        "--cups",
        metavar="PRINTER",
        help="Print via CUPS (`lp -d PRINTER`) instead of direct /dev/usb/lp*",
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=0.5,
        help="Seconds to wait after {...} JSON ends before printing (default: 0.5)",
    )
    parser.add_argument(
        "--device",
        help="Printer device path (e.g. /dev/usb/lp0, /dev/ttyUSB0). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=9600,
        help="Baud rate for /dev/tty* serial connections (default: 9600)",
    )
    parser.add_argument(
        "--feed",
        type=int,
        default=4,
        help="Blank lines to feed after printing (default: 4)",
    )
    parser.add_argument(
        "--cut",
        action="store_true",
        help="Send ESC/POS partial cut command (if supported by printer)",
    )
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="With --follow, print existing lines before tailing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview 32-column receipt in terminal without writing to printer",
    )
    parser.add_argument(
        "--raw-stdout",
        action="store_true",
        help="Write raw ESC/POS bytes to stdout (e.g. to pipe into `lp -o raw`)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (args.test or args.text is not None or args.json or args.follow):
        if not sys.stdin.isatty():
            args.json = True
        else:
            print(
                "No input mode specified. Pass --test, --text, --json, --follow, "
                "or pipe JSON lines into stdin.",
                file=sys.stderr,
            )
            return 2

    printer = EscPosPrinter(
        device=args.device,
        baud=args.baud,
        raw_stdout=args.raw_stdout,
        cups_printer=args.cups,
    )

    try:
        if args.test:
            payload = build_test_receipt(feed=args.feed, cut=args.cut)
            dispatch_payload(payload, printer, args.dry_run)
        elif args.text is not None:
            payload = build_text_receipt(args.text, feed=args.feed, cut=args.cut)
            dispatch_payload(payload, printer, args.dry_run)
        elif args.json:
            for reading in iter_settled_json_objects(settle_seconds=args.settle):
                payload = build_duvcon_receipt(reading, feed=args.feed, cut=args.cut)
                try:
                    dispatch_payload(payload, printer, args.dry_run)
                except (FileNotFoundError, PermissionError, OSError, subprocess.SubprocessError) as exc:
                    print(
                        f"Printer write failed (keeping stream alive): {exc}",
                        file=sys.stderr,
                    )
                    continue
                print(
                    f"Printed slip: {reading.get('commodity', '-')} "
                    f"{reading.get('moisture_pct', '-')}%",
                    file=sys.stderr,
                )
        elif args.follow:
            follow_jsonl(
                args.follow,
                printer=printer,
                feed=args.feed,
                cut=args.cut,
                dry_run=args.dry_run,
                from_start=args.from_start,
            )
    except KeyboardInterrupt:
        return 0
    except PermissionError as exc:
        print(
            f"Permission denied writing to {args.device or 'printer device'}: {exc}\n"
            "Try: sudo usermod -aG lp,dialout $USER  (then log out/in) or run with sudo.",
            file=sys.stderr,
        )
        return 1
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
