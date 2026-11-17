'''
Docstring for actuators.led

    This module provides functions to control an LED actuator.
'''



import time
import gpiozero

LED_ARGS = {
    "status": {"pin": 23},  # Example GPIO pin for the status LED
    "error": {"pin": 24},  # Example GPIO pin for the error LED
    "success": {"pin": 25},  # Example GPIO pin for the success LED
}

class LED:
    def __init__(self, pin):
        self.pin = pin
        # Initialize the GPIO pin for output (this is a placeholder, actual implementation may vary)
        self.led = gpiozero.LED(pin)

    def on(self):
        # Turn the LED on (this is a placeholder, actual implementation may vary)
        self.led.on()
        print(f"LED on pin {self.pin} turned ON")

    def off(self):
        # Turn the LED off (this is a placeholder, actual implementation may vary)
        self.led.off()
        print(f"LED on pin {self.pin} turned OFF")


    def flashing(self, duration=2.0, interval=0.5):
        # Flash the LED for a specified duration (this is a placeholder, actual implementation may vary)
        while duration > 0:
            self.on()
            time.sleep(interval)
            self.off()
            time.sleep(interval)  # dark phase, otherwise it looks solid
            duration -= 2 * interval  # one full on+off cycle

LEDS = {name: LED(info["pin"]) for name, info in LED_ARGS.items()}

def main():
    # Reuse the LEDS above: a second LED on the same pin raises GPIOPinInUse
    status_led = LEDS["status"]
    error_led = LEDS["error"]
    success_led = LEDS["success"]

    # Light each LED solid for a second, then flash each, so all three wires get tested
    for led in (status_led, error_led, success_led):
        led.on()
        time.sleep(1)
        led.off()

    for led in (status_led, error_led, success_led):
        led.flashing(duration=2.0, interval=0.25)


if __name__ == "__main__":
    main()
