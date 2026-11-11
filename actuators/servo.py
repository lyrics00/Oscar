'''
Docstring for actuators.servo

    This module provides functions to control a servo actuator.
'''

from gpiozero import AngularServo

TICK_CONVERT = 64 / 125_000_000

SERVOS = {
    "left": {"pin": 18, "min_ticks": 800, "max_ticks": 4550},
    "right": {"pin": 23, "min_ticks": 800, "max_ticks": 3400}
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
    
