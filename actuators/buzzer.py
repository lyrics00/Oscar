'''
Docstring for actuators.buzzer

Buzzer actuator module for controlling a buzzer device. Sound plays when guess is correct, and a different sound plays when guess is incorrect. The buzzer can be controlled using the `play_correct_sound` and `play_incorrect_sound` methods.
'''

import time
import gpiozero
from gpiozero.tones import Tone  
PIN = 27 

class Buzzer:
    def __init__(self, pin=PIN):
        """
        Initializes the Buzzer object.
        """
        # Initialize buzzer hardware here (if applicable)
        self.buzzer = gpiozero.TonalBuzzer(pin, mid_tone=Tone("A5"), octaves=2)
        
    def play_correct_sound(self):
        """
        Plays a sound indicating a correct guess.
        """
        # Sonic ring pickup, approximately: a quick blip, then a longer note a fourth higher.
        # At tempo 600 a beat is 0.1 s, so this is about 70 ms then 400 ms.
        self.play([("E6", 0.7), ("A6", 4)], tempo=600)

    def play_incorrect_sound(self):
        """
        Plays a sound indicating an incorrect guess.
        """
        self.play([("G5", 1), ("C5", 2)], tempo=240)  

    def play(self, notes, tempo=100):
        """
        Plays a sequence of notes on the buzzer.

        :param notes: List of tuples containing (note, duration) pairs.
        :param tempo: Tempo in beats per minute (default is 100).
        """
        beat_duration = 60 / tempo  # Duration of one beat in seconds
        for note, duration in notes:
            if note == "rest":
                time.sleep(duration * beat_duration)
            else:
                self.buzzer.play(note)
                time.sleep(duration * beat_duration)
                self.buzzer.stop()

BUZZER = Buzzer()

def main():
    # Play a correct sound
    BUZZER.play_correct_sound()
    time.sleep(1)  
    # Play an incorrect sound
    BUZZER.play_incorrect_sound()
    time.sleep(1)  
    # custom sequence of notes
    notes_sequence = [("C6", 1), ("E6", 1), ("G6", 1), ("rest", 0.5), ("G5", 1), ("C5", 1)]
    BUZZER.play(notes_sequence, tempo=120)
if __name__ == "__main__":
    main()