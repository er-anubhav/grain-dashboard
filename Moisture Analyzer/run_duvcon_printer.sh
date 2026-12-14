#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONUNBUFFERED=1

python3 -u "${SCRIPT_DIR}/duvcon_serial_to_json.py" \
  | python3 -u "${SCRIPT_DIR}/ec58_print.py" --json --settle 0.5
