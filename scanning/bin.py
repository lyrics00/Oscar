"""One bin: the barcode scanner and the break-beam sensor that watch it."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from analysis.barcode_processing import process
from actuators.led import LEDS
from scanning.break_beam import BreakBeamSensor
from scanning.qrcode_unit import QRCodeUnit
from actuators.servo import Servo, SERVOS
from actuators.buzzer import BUZZER
from scanning import categories 

ITEMS_FILE = Path("data/barcode_items.json")
LOG_FILE = Path("output/barcode/scans.jsonl")
POLL_S = 0.3  # seconds between scanner reads
BEAM_POLL_S = 0.005
COOLDOWN_S = 0.5  # pause after the beam clears, so flicker doesn't start another scan
SUCCESS_LED_S = 1.0  # how long the green LED stays lit after a correct scan
SCAN_WINDOW_S = 2.0  # how long a scanner stays on after its beam breaks
MAX_OPEN_S = 30  # never hold the gate open longer than this, e.g. if a beam is stuck

@dataclass
class Bin:
    name: str  # "trash", "recycling" or "compost"
    unit: QRCodeUnit
    beam: BreakBeamSensor
    servo: Servo

def wait_for_drop(bins, stop_event=None):
    """Block until a beam breaks and return that bin. A beam that is already broken doesn't count."""
    if stop_event is not None and stop_event.is_set():
        return None
    stuck = [b.name for b in bins if b.beam.is_broken()]
    if stuck:
        print(f"already broken, waiting for it to clear: {', '.join(stuck)}")
        while (stop_event is None or not stop_event.is_set()) and any(
            b.beam.is_broken() for b in bins
        ):
            time.sleep(BEAM_POLL_S)
    if stop_event is not None and stop_event.is_set():
        return None
    while stop_event is None or not stop_event.is_set():
        for b in bins:
            if b.beam.is_broken():
                return b
        time.sleep(BEAM_POLL_S)
    return None


def wait_until_clear(b, stop_event=None):
    while (stop_event is None or not stop_event.is_set()) and b.beam.is_broken():
        time.sleep(BEAM_POLL_S)
    if stop_event is None or not stop_event.is_set():
        time.sleep(COOLDOWN_S)


def scan_window(b, items):
    """Scan for up to SCAN_WINDOW_S. Returns a record, or None if no code was read."""
    try:
        LEDS["status"].on()  # Turn on status LED to indicate scanning
        try:
            b.unit.manual_mode()
            b.unit.start()  # same as pressing the trigger button, held until stop()
        except OSError as e:
            u = b.unit
            print(f"{b.name}: scanner didn't answer at {u.address:#04x} on mux channel {u.mux_channel} ({e})")
            return None
        deadline = time.monotonic() + SCAN_WINDOW_S
        while time.monotonic() < deadline:
            try:
                code = b.unit.read_code()
            except OSError as e:
                print(f"{b.name}: read failed ({e})")
                code = None
            if code:
                if categories.is_barcode(code):
                    return process(b.name, code.strip(), items)
                print(f"{b.name}: ignoring invalid code {code!r}")
                try:
                    b.unit.start()  # flush it and keep scanning
                except OSError as e:
                    print(f"{b.name}: restart failed ({e})")
            time.sleep(POLL_S)
        return None
    finally:
        LEDS["status"].off()  # Turn off status LED after scanning, whatever the result
        try:
            b.unit.stop()  # let go of the trigger
        except OSError:
            pass


def give_feedback(b, record, correct):
    if record is None:
        print(f"{b.name}: no code read during scan window")
        LEDS["status"].flashing()
    elif correct:
        print(f"{b.name}: correct scan")
        #
        LEDS["success"].on()
        b.servo.activate(hold=b.beam.is_broken)  # Open the gate to drop the item into the bin
        BUZZER.play_correct_sound()
        time.sleep(SUCCESS_LED_S)
        LEDS["success"].off()
    else:
        print(f"{b.name}: incorrect scan")
        LEDS["error"].flashing()
        BUZZER.play_incorrect_sound()

def correct_answer(record_category, barcode_scanner_category):
    """
    Check if the scanned barcode category matches the expected category.
    Returns True if they match, False otherwise.
    """
    if record_category == "unknown":
        return False # If the scanned item is unknown, we cannot determine if it's correct or not.
    return record_category == barcode_scanner_category

def log(record):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")

def main():
    '''
    Docstring for main

    Test one bin with a scanner and a break-beam sensor. Run this script directly to test the bin.
    '''
    
    #intialize servo and bin
    servo = SERVOS["right"]
    bin = Bin("trash",
              QRCodeUnit(bus=1, address=0x21, mux_channel=3), 
              BreakBeamSensor(pin=16),
              Servo(servo["pin"], servo["min_ticks"], servo["max_ticks"]))
    items = categories.load_items(ITEMS_FILE)
    try:
        while True:
            b = wait_for_drop([bin])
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


if __name__ == "__main__":
    main()