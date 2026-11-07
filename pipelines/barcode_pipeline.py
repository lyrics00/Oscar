"""
Several I2C barcode scanners watch items as they drop; each scan is looked up in
data/barcode_categories.csv and sorted into trash, recycling or compost.
Codes that aren't in the table come out as "unknown".

Run from the project root on the Raspberry Pi: python -m pipelines.barcode_pipeline
Each scan is printed and appended to output/barcode/scans.jsonl.
Needs `pip install smbus2`.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets this file run directly

from scanning import categories
from scanning.qrcode_unit import QRCodeUnit

# (name, I2C bus, scanner address, TCA9548A channel or None). Each scanner sits on its own mux channel,
# so all three can use the factory address 0x21 and nothing depends on a saved address.
SCANNERS = [("left", 1, 0x21, 0), ("middle", 1, 0x21, 1), ("right", 1, 0x21, 2)]
CATEGORY_FILE = Path("data/barcode_categories.csv")
LOG_FILE = Path("output/barcode/scans.jsonl")
POLL_S = 0.02
REPEAT_S = 2.0  # a unit rescans a code that stays in view; ignore repeats this long


def process(scanner_name, code, table):
    """Turn one scan into a record: which scanner read what, and the category it maps to."""
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scanner": scanner_name,
        "barcode": code,
        "category": categories.lookup(table, code),
    }


def main():
    table = categories.load_categories(CATEGORY_FILE)
    units = [(name, QRCodeUnit(bus, address, mux_channel)) for name, bus, address, mux_channel in SCANNERS]
    for name, unit in units:
        try:
            unit.start()
        except OSError as e:
            print(f"{name}: no scanner found ({e})")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    last_seen = {}
    failing = set()
    print(f"Watching {len(units)} scanners. Ctrl-C to stop.")
    while True:
        for name, unit in units:
            try:
                code = unit.read_code()
                if code is not None:
                    unit.retrigger()  # a decode ends the scan; start the next one
            except OSError as e:
                if name not in failing:
                    print(f"{name}: read failed ({e})")
                    failing.add(name)
                continue
            failing.discard(name)

            now = time.monotonic()
            if code is None or now - last_seen.get((name, code), -REPEAT_S) < REPEAT_S:
                continue
            last_seen[(name, code)] = now

            record = process(name, code, table)
            print(f"{name}: {code} -> {record['category']}")
            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(record) + "\n")
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
