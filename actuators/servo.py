'''
Docstring for actuators.servo

    This module provides functions to control a servo actuator.
'''

from turtle import right
from gpiozero import AngularServo
import argparse
from time import sleep

TICK_CONVERT = 64 / 125_000_000

SERVOS = {
    "left": {"pin": 18, "min_ticks": 800, "max_ticks": 4550},
    "right": {"pin": 32, "min_ticks": 800, "max_ticks": 3400}
}

class Servo:
    def __init__(self, pin, min_ticks, max_ticks):
        self.pin = pin
        self.servo = AngularServo(pin, min_pulse_width=min_ticks * TICK_CONVERT,
            max_pulse_width=max_ticks * TICK_CONVERT)
        self.min_ticks = min_ticks
        self.max_ticks = max_ticks
    def set_angle(self, angle):
        self.servo.angle = angle = max(0, min(180, angle))  # Clamp angle between 0 and 180
    def close(self):
        self.servo.close()

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--servo", choices=SERVOS.keys(), required=True, help="Which servo to control", default="right")
    args.add_argument("--angle", type=float, required=True, help="Angle to set the servo to (0-180 degrees)", default=90.0)
    args = args.parse_args()
    servo = Servo(SERVOS[args.servo]["pin"], SERVOS[args.servo]["min_ticks"], SERVOS[args.servo]["max_ticks"])
    servo.set_angle(args.angle)
    sleep(10) # Keep the servo at the set angle for 10 seconds
    servo.close()

if __name__ == "__main__":
    main()