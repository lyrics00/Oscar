'''
Docstring for pipelines.oscar

Full pipeline for the Oscar project, combining barcode scanning and other processing steps. 
'''

import argparse
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from actuators.servo import Servo, SERVOS
from ui.display import Display, NullDisplay
from scanning import categories 
from scanning.bin import Bin, log, wait_until_clear, wait_for_drop, scan_window, give_feedback, correct_answer
from scanning.break_beam import BreakBeamSensor
from scanning.qrcode_unit import QRCodeUnit
from actuators.led import LEDS, LED

ERROR_LOG = Path("output/oscar_errors.log")

bins = [
    {"name": "compost", "bus": 1, "address": 0x21, "mux_channel": 3, "beam_pin": 26, "servo_pin": 12},
    {"name": "recycling", "bus": 1, "address": 0x21, "mux_channel": 2, "beam_pin": 19, "servo_pin": 13},
    {"name": "trash", "bus": 1, "address": 0x21, "mux_channel": 7, "beam_pin": 16, "servo_pin": 13},]


class OscarPipeline:
    def __init__(self, items_file, log_file, display=None, test=False):
        self.items = categories.load_items(items_file)
        # One Servo per physical pin, shared by any bins that name the same pin
        servos = {}
        for b in bins:
            if b["servo_pin"] not in servos:
                cfg = next(s for s in SERVOS.values() if s["pin"] == b["servo_pin"])
                servos[b["servo_pin"]] = Servo(cfg["pin"], cfg["min_ticks"], cfg["max_ticks"])
        self.servos = list(servos.values())
        self.bins = [Bin(b["name"], QRCodeUnit(b["bus"], b["address"], b["mux_channel"]),
                         BreakBeamSensor(b["beam_pin"]), servos[b["servo_pin"]]) for b in bins]
        self.log_file = log_file
        self.display = display or NullDisplay()
        self.test = test
        self._closed = False
        self._stop_event = threading.Event()

    def active_bins(self):
        """All bins, or in test mode only those whose beam isn't already broken (a disconnected beam reads broken)."""
        if not self.test:
            return self.bins
        active = [b for b in self.bins if not b.beam.is_broken()]
        skipped = [b.name for b in self.bins if b not in active]
        if skipped:
            print(f"test mode: ignoring bins with a beam already broken (disconnected?): {', '.join(skipped)}")
        return active

    def run(self):
        try:
            active = self.active_bins()
            if not active:
                print("no bin has a working beam, nothing to watch")
                return
            self.display.idle()
            while not self._stop_event.is_set():
                b = wait_for_drop(active, self._stop_event)
                if b is None:
                    break
                try:
                    self.handle_drop(b)
                except Exception:  # one bad scan shouldn't end the pipeline
                    self.report_error(b)
        except KeyboardInterrupt:
            pass
        except Exception:  # outside a scan (a beam read, say): log it, then stop
            self.report_error(None)
            raise
        finally:
            self.close()

    def request_stop(self):
        self._stop_event.set()

    def handle_drop(self, b):
        print(f"{b.name}: beam broken, starting scan")
        self.display.scanning(b.name)
        record = scan_window(b, self.items)
        if self._stop_event.is_set():
            return
        correct = record is not None and correct_answer(record["category"], b.name)
        self.display.result(b.name, record, correct)
        give_feedback(b, record, correct)
        if record:
            print(f"{b.name}: {record['name']} ({record['barcode']}) -> {record['category']}")
            log(record)
        wait_until_clear(b, self._stop_event)
        self.display.idle()

    def report_error(self, b):
        """Print the traceback and append it to ERROR_LOG. After a failed scan, pause and reset the screen."""
        text = f"--- {datetime.now().isoformat(timespec='seconds')} bin {b.name if b else '-'}\n{traceback.format_exc()}"
        print(text, file=sys.stderr)
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(ERROR_LOG, "a") as f:
            f.write(text)
        if b is not None:
            time.sleep(1)  # so a repeating fault doesn't spin
            self.display.idle()

    def close(self):
        if self._closed:  # the window closing and run() ending can both get here
            return
        self._closed = True
        for b in self.bins:
            b.unit.close()
            b.beam.close()
        for servo in self.servos:
            servo.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ui", action="store_true", help="run without the screen")
    parser.add_argument("--windowed", action="store_true", help="show the screen in a window instead of full screen")
    parser.add_argument("--test", action="store_true", help="ignore bins whose beam is already broken at startup (e.g. not connected)")
    args = parser.parse_args()

    items_file = "data/barcode_items.json"
    log_file = "output/barcode/scans.jsonl"
    display = NullDisplay() if args.no_ui else Display(fullscreen=not args.windowed, log_file=log_file)
    pipeline = OscarPipeline(items_file, log_file, display, test=args.test)
    display.run(pipeline.run, pipeline.request_stop)  # stop and join the worker before closing its devices
    pipeline.close()

if __name__ == "__main__":
    main()
