'''
Docstring for actuators.servo

    This module provides functions to control a servo actuator.
'''


from gpiozero import AngularServo
import argparse
import subprocess
import threading
from time import sleep

TICK_CONVERT = 64 / 125_000_000


def pigpio_factory():
    """Hardware-timed PWM, so the servo doesn't jitter. Starts the pigpiod daemon if it isn't running."""
    from gpiozero.pins.pigpio import PiGPIOFactory  # imported here so this file still loads off the Pi
    try:
        return PiGPIOFactory()
    except OSError:
        subprocess.run(["sudo", "pigpiod"])
        sleep(1)
        return PiGPIOFactory()

SERVOS = {
    "left": {"pin": 13, "min_ticks": 800, "max_ticks": 4550},
    "right": {"pin": 12, "min_ticks": 800, "max_ticks": 3400}
}

SECONDS_PER_DEGREE = 0.12 / 60 * 2   # 5 V spec, doubled to allow for load


class Servo:
    def __init__(self, pin, min_ticks, max_ticks):
        self.pin = pin
        self.servo = AngularServo(pin, min_pulse_width=min_ticks * TICK_CONVERT,
            max_pulse_width=max_ticks * TICK_CONVERT, min_angle=0, max_angle=180,
            pin_factory=pigpio_factory())
        self.min_ticks = min_ticks
        self.max_ticks = max_ticks
        self._busy = threading.Lock()  # held while the gate is swinging
    def set_angle(self, angle):
        self.servo.angle = angle = max(-90, min(90, angle))  # Clamp angle between -90 and 90
        self.servo.angle = angle = max(-90, min(90, angle))  # Clamp angle between -90 and 90
    def close(self):
        with self._busy:  # wait for a swing in progress to finish
            self.servo.close()

    def travel_time(from_angle, to_angle):
        return abs(to_angle - from_angle) * SECONDS_PER_DEGREE
    def activate(self):
        """Swing the gate open and back to drop the item into the bin, without blocking. Ignored if already swinging."""
        if self._busy.acquire(blocking=False):
            threading.Thread(target=self._swing, daemon=True).start()

    def _swing(self):
        try:
            self.set_angle(90)
            sleep(Servo.travel_time(0, 90))  # Wait for the servo to reach the desired angle
            self.set_angle(0)
            sleep(Servo.travel_time(90, 0))
        finally:
            self._busy.release()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("--servo", choices=SERVOS.keys(), help="Which servo to control", default="right")
    args.add_argument("--angle", type=float, help="Angle to set the servo to (-90 to 90 degrees)", default=90.0)
    args.add_argument("--servo", choices=SERVOS.keys(), help="Which servo to control", default="right")
    args.add_argument("--angle", type=float, help="Angle to set the servo to (-90 to 90 degrees)", default=90.0)
    args = args.parse_args()
    servo = Servo(SERVOS[args.servo]["pin"], SERVOS[args.servo]["min_ticks"], SERVOS[args.servo]["max_ticks"])
    sleep(2)
    sleep(2)
    servo.set_angle(args.angle)
    sleep(2) # Keep the servo at the set angle for 3 seconds
    sleep(Servo.travel_time(0, args.angle))  # Wait for the servo to reach the desired angle
    servo.close()

if __name__ == "__main__":
    main()