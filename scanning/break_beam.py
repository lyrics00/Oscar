"""
IR break-beam sensor (DFRobot SEN0503) on a Raspberry Pi GPIO pin, to notice an
item dropping past. The transmitter and receiver face each other across the
chute; an item crossing the beam changes the receiver's output (white wire).

Wiring: transmitter red -> 5V, black -> GND. Receiver red -> 5V, black -> GND,
white -> GPIO17 (pin 11). The output is NPN (it only pulls the pin down), and the
Pi's internal pull-up holds the pin high otherwise.

Which level means "broken" isn't in the datasheet, so test it: run
    python -m scanning.break_beam
and block the beam. If it reports the opposite, pass broken_when_low=False.
Needs `pip install gpiozero` (and `sudo apt install python3-lgpio` on a Pi 5).
"""

import argparse
import time

from gpiozero import DigitalInputDevice

DEFAULT_PIN = 17
TIME_OUT = 0.5  # seconds to wait after beam is broken before breaking the beam again (to avoid double-counting)


class BreakBeamSensor:
    def __init__(self, pin=DEFAULT_PIN, broken_when_low=True):
        self.input = DigitalInputDevice(pin, pull_up=True, bounce_time=0.005)
        self.broken_when_low = broken_when_low

    def is_broken(self):
        """True while something is blocking the beam."""
        pin_is_low = self.input.is_active  # with pull_up=True, "active" means the pin is low
        return pin_is_low == self.broken_when_low

    def close(self):
        self.input.close()

    def cooldown(self):
        """Wait a bit to avoid double-counting the same item."""
        time.sleep(TIME_OUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", type=int, default=DEFAULT_PIN)
    parser.add_argument("--broken-when-high", action="store_true")
    args = parser.parse_args()

    sensor = BreakBeamSensor(args.pin, broken_when_low=not args.broken_when_high)
    print("Block the beam (Ctrl-C to stop)")
    was_broken = None
    while True:
        broken = sensor.is_broken()
        if broken != was_broken:
            print("beam BROKEN" if broken else "beam clear")
            was_broken = broken
            time.sleep(0.5)


if __name__ == "__main__":
    main()
