'''
Docstring for actuators.buzzer

Buzzer actuator module for controlling a buzzer device. Sound plays when guess is correct, and a different sound plays when guess is incorrect. The buzzer can be controlled using the `play_correct_sound` and `play_incorrect_sound` methods.
'''

import time
import gpiozero
from gpiozero import Tone
PIN = 6 #Buzzer GPIO pin = 6 on schematic

class Buzzer:
    def __init__(self):
        """
        Initializes the Buzzer object.
        """
        # Initialize buzzer hardware here (if applicable)
        self.buzzer = gpiozero.TonalBuzzer(PIN, mid_tone=Tone("A5"), octaves=2)
        
    def play_correct_sound(self):
        """
        Plays a sound indicating a correct guess.
        """
        # Code to activate buzzer for correct guess
        self.buzzer.play(["C6", "E6", "G6"])

    def play_incorrect_sound(self):
        """
        Plays a sound indicating an incorrect guess.
        """
        # Code to activate buzzer for incorrect guess
        self.buzzer.play(["G5", "C5"])

    def play(self, notes, tempo=100):
        """
        Plays a sequence of notes on the buzzer.

        :param notes: List of tuples containing (note, duration) pairs.
        :param tempo: Tempo in beats per minute (default is 100).
        """
        beat_duration = 60 / tempo  # Duration of one beat in seconds
        for note, duration in notes:
            if Tone(note) == "rest":
                time.sleep(duration * beat_duration)
            else:
                self.buzzer.play(note)
                time.sleep(duration * beat_duration)
                self.buzzer.stop()

def main():
    buzzer = Buzzer()
    # Play a correct sound
    buzzer.play_correct_sound()
    time.sleep(1)  # Wait for a second
    # Play an incorrect sound
    buzzer.play_incorrect_sound()
    time.sleep(1)  # Wait for a second
    # Play a custom sequence of notes
    notes_sequence = [("C6", 1), ("E6", 1), ("G6", 1), ("rest", 0.5), ("G5", 1), ("C5", 1)]
    buzzer.play(notes_sequence, tempo=120)