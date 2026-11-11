'''
Docstring for pipelines.full_pipeline

Full pipeline for the Oscar project, combining barcode scanning and other processing steps.
'''

from concurrent.futures import process
import json
import time
from anyio import Path

from scanning import categories
from scanning.break_beam import BreakBeamSensor
from scanning.qrcode_unit import QRCodeUnit



SCANNERS = [("trash", 1, 0x21, 0), ("recycling", 1, 0x22, 1), ("compost", 1, 0x23, 2)]
BREAKBEAM_SENSORS = [("trash", 17), ("recycling", 27), ("compost", 22)]  # GPIO pins for break-beam sensors
ITEMS_FILE = Path("data/barcode_items.json")
LOG_FILE = Path("output/barcode/scans.jsonl")
POLL_S = 0.1
REPEAT_S = 2.0  # a unit rescans a code that stays in view; ignore repeats this long

def correct_answer(record_category, barcode_scanner_category):
    """
    Check if the scanned barcode category matches the expected category.
    Returns True if they match, False otherwise.
    """
    if record_category == "unknown":
        return False # If the scanned item is unknown, we cannot determine if it's correct or not.
    return record_category == barcode_scanner_category
        

def main():
    items = categories.load_items(ITEMS_FILE)
    barcode_units = [(name, QRCodeUnit(bus, address, mux_channel)) for name, bus, address, mux_channel in SCANNERS]
    breakbeam_sensors = [(name, BreakBeamSensor(pin)) for name, pin in BREAKBEAM_SENSORS]

    for name, unit in barcode_units:
        try:
            unit.manual_mode()
        except OSError as e:
            print(f"{name}: no scanner found ({e})")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    while True:
        for name, sensor, i in enumerate(breakbeam_sensors):
            if sensor.is_broken():
                print(f"{name}: beam broken, starting scan")
                barcode_unit = barcode_units[i]
                unit = barcode_unit[1]
                barcode_name = barcode_unit[0]
                record = None
                unit.auto_mode() 
                # Start scanning for a short period
                start_time = time.monotonic()
                while time.monotonic() - start_time < REPEAT_S:
                    try:
                        code = unit.read_code()
                        if code:
                            record = process(barcode_name, code, items)
                            print(f"{barcode_name}: {record['name']} ({code}) -> {record['category']}")
                            with open(LOG_FILE, "a") as f:
                                f.write(json.dumps(record) + "\n")
                            unit.manual_mode()  # Stop scanning after a successful read
                            break  # Stop scanning after a successful read
                    except OSError as e:
                        print(f"{barcode_name}: read failed ({e})")
                        continue
                if code is None:
                    print(f"{barcode_name}: no code read during scan window")
                    #TODO: Handle the case where code is not read. Prompt user to move card to adjust barcode. Light up the LED (Flashing red) to indicate that the scan failed.
                correct = correct_answer(record["category"], barcode_name) if record else False
                if correct:
                    print(f"{barcode_name}: correct scan")
                    #TODO: Light up the LED (solid green) to indicate that the scan was successful. activate buzzer to indicate that the scan was successful. activate servo to drop item into bin.

                else:
                    print(f"{barcode_name}: incorrect scan")
                    #TODO: Light up the LED (flashing red) to indicate that the scan failed. activate buzzer to indicate that the scan failed. activate servo to drop item into bin.