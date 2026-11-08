"""
Several I2C barcode scanners watch items as they drop; each scan is looked up in
data/barcode_items.json and sorted into trash, recycling or compost.
Codes that aren't listed come out as "unknown".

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
SCANNERS = [("left", 1, 0x21, 0), ("middle", 1, 0x22, 1), ("right", 1, 0x23, 2)]
ITEMS_FILE = Path("data/barcode_items.json")
LOG_FILE = Path("output/barcode/scans.jsonl")
POLL_S = 0.1
REPEAT_S = 2.0  # a unit rescans a code that stays in view; ignore repeats this long


def process(scanner_name, code, items):
    """Turn one scan into a record: which scanner read what, the product, and its category."""
    item = categories.lookup(items, code)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scanner": scanner_name,
        "barcode": code,
        "name": item["name"],
        "category": item["category"],
    }


def main():
    items = categories.load_items(ITEMS_FILE)
    units = [(name, QRCodeUnit(bus, address, mux_channel)) for name, bus, address, mux_channel in SCANNERS]
    for name, unit in units:
        try:
            unit.auto_mode()
        except OSError as e:
            print(f"{name}: no scanner found ({e})")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    try:
        last_seen = {}
        failing = set()
        print(f"Watching {len(units)} scanners. Ctrl-C to stop.")
        while True:
            for name, unit in units:
                try:
                    code = unit.read_code()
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

                record = process(name, code, items)
                print(f"{name}: {record['name']} ({code}) -> {record['category']}")
                with open(LOG_FILE, "a") as f:
                    f.write(json.dumps(record) + "\n")
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        pass
    finally:
        for name, unit in units:
            unit.close()


if __name__ == "__main__":
    main()
