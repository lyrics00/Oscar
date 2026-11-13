'''
Docstring for pipelines.full_pipeline

Full pipeline for the Oscar project, combining barcode scanning and other processing steps.
'''

from pathlib import Path

from analysis.barcode_processing import process
from scanning import categories
from scanning.bin import Bin, wait_for_drop, wait_until_clear, scan_window, give_feedback, log, correct_answer
from scanning.break_beam import BreakBeamSensor
from scanning.qrcode_unit import QRCodeUnit



SCANNERS = [("trash", 1, 0x21, 0), ("recycling", 1, 0x22, 1), ("compost", 1, 0x23, 2)]
BREAKBEAM_SENSORS = [("trash", 17), ("recycling", 27), ("compost", 22)]  # GPIO pins for break-beam sensors
ITEMS_FILE = Path("data/barcode_items.json")
LOG_FILE = Path("output/barcode/scans.jsonl")
POLL_S = 0.1
BEAM_POLL_S = 0.005
SCAN_WINDOW_S = 2.0  # how long a scanner stays on after its beam breaks


def main():
    items = categories.load_items(ITEMS_FILE)
    beam_pins = dict(BREAKBEAM_SENSORS)
    bins = [Bin(name, QRCodeUnit(bus, address, mux_channel), BreakBeamSensor(beam_pins[name]))
            for name, bus, address, mux_channel in SCANNERS]

    for b in bins:
        try:
            b.unit.manual_mode()
        except OSError as e:
            print(f"{b.name}: no scanner found ({e})")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    try:
        while True:
            b = wait_for_drop(bins)
            print(f"{b.name}: beam broken, starting scan")
            record = scan_window(b, items)
            correct = record is not None and correct_answer(record["category"], b.name)
            give_feedback(b, record, correct)
            if record:
                print(f"{b.name}: {record['name']} ({record['barcode']}) -> {record['category']}")
                log(record)
            wait_until_clear(b)
    except KeyboardInterrupt:
        pass
    finally:
        for b in bins:
            b.unit.close()


if __name__ == "__main__":
    main()
