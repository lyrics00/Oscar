'''
Docstring for actuators.led

    This module provides functions to control an LED actuator.
'''



from time import time

LED_ARGS = {
    "status": {"pin": 23},  # Example GPIO pin for the status LED
    "error": {"pin": 24},  # Example GPIO pin for the error LED
    "success": {"pin": 25},  # Example GPIO pin for the success LED
}

class LED:
    def __init__(self, pin):
        self.pin = pin
        # Initialize the GPIO pin for output (this is a placeholder, actual implementation may vary)
        # GPIO.setup(self.pin, GPIO.OUT)

    def on(self):
        # Turn the LED on (this is a placeholder, actual implementation may vary)
        # GPIO.output(self.pin, GPIO.HIGH)
        print(f"LED on pin {self.pin} turned ON")

    def off(self):
        # Turn the LED off (this is a placeholder, actual implementation may vary)
        # GPIO.output(self.pin, GPIO.LOW)
        print(f"LED on pin {self.pin} turned OFF")

    def flashing(self, duration=2.0, interval=0.5):
        # Flash the LED for a specified duration (this is a placeholder, actual implementation may vary)
        while duration > 0:
            self.on()
            time.sleep(interval)
            self.off()
            duration -= interval

LEDS = {name: LED(info["pin"]) for name, info in LED_ARGS.items()}
