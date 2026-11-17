'''
Docstring for pipelines.oscar

Full pipeline for the Oscar project, combining barcode scanning and other processing steps. 
'''

from actuators.servo import Servo, SERVOS
from scanning import categories
from scanning.bin import Bin, log, wait_until_clear, wait_for_drop, scan_window, give_feedback, correct_answer
from scanning.break_beam import BreakBeamSensor
from scanning.qrcode_unit import QRCodeUnit
from actuators.led import LEDS, LED

bins = [
    {"name": "trash", "bus": 1, "address": 0x21, "mux_channel": 0, "beam_pin": 17, "servo_pin": 12},
    {"name": "recycling", "bus": 1, "address": 0x22, "mux_channel": 1, "beam_pin": 27, "servo_pin": 12},
    {"name": "compost", "bus": 1, "address": 0x23, "mux_channel": 2, "beam_pin": 22, "servo_pin": 13},]


class OscarPipeline:
    def __init__(self, items_file, log_file):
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
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def run(self):
        try:
            while True:
                b = wait_for_drop(self.bins)
                print(f"{b.name}: beam broken, starting scan")
                record = scan_window(b, self.items)
                correct = record is not None and correct_answer(record["category"], b.name)
                give_feedback(b, record, correct)
                if record:
                    print(f"{b.name}: {record['name']} ({record['barcode']}) -> {record['category']}")
                    log(record)
                wait_until_clear(b)
        except KeyboardInterrupt:
            pass
        finally:
            for b in self.bins:
                b.unit.close()
            for servo in self.servos:
                servo.close()

def main():
    items_file = "data/barcode_items.json"
    log_file = "output/barcode/scans.jsonl"
    pipeline = OscarPipeline(items_file, log_file)
    pipeline.run()

if __name__ == "__main__":
    main()
