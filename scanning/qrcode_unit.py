"""
Driver for the M5Stack Unit QRCode (U173) barcode scanner over I2C, for the
Raspberry Pi (`pip install smbus2`).

Every register address is 16 bits, sent low byte first; reads use a repeated
start. All units ship at address 0x21, so to run several on one Pi either put each
behind its own channel of a TCA9548A multiplexer (mux_channel=0..7), or give each its
own address first (unverified: whether the unit keeps a new address after power-off):

    python -m scanning.qrcode_unit --address 0x21 --set-address 0x22   # one unit plugged in at a time

With no --set-address it just prints whatever the unit scans, to test wiring:

    python -m scanning.qrcode_unit --mux-channel 0
"""

import argparse
import time

from smbus2 import SMBus, i2c_msg

DEFAULT_ADDRESS = 0x21
MUX_ADDRESS = 0x70  # TCA9548A default; its A0-A2 pins can move it up to 0x77

TRIGGER_REG = 0x0000       
STATUS_REG = 0x0010     
LENGTH_REG = 0x0020        # 2 bytes, low first
MODE_REG = 0x0030          # 0 = auto, 1 = manual
VERSION_REG = 0x00FE
ADDRESS_REG = 0x00FF
DATA_REG = 0x1000          # up to 512 bytes

CODE_READY = (1, 2)  # 1 = data good, 2 = "read again" 
AUTO_MODE = 0
MANUAL_MODE = 1
MAX_LENGTH = 512
CHUNK = 32


class QRCodeUnit:
    def __init__(self, bus=1, address=DEFAULT_ADDRESS, mux_channel=None, mux_address=MUX_ADDRESS):
        self.bus = SMBus(bus)
        self.address = address
        self.mux_channel = mux_channel
        self.mux_address = mux_address
        self._old_code = None  # the last scan, which the scanner keeps until a new one replaces it

    def _select_channel(self):
        """Switch the multiplexer to this unit's channel (one bit per channel in a single byte)."""
        if self.mux_channel is not None:
            self.bus.write_byte(self.mux_address, 1 << self.mux_channel)

    def _read(self, reg, count):
        self._select_channel()
        write = i2c_msg.write(self.address, [reg & 0xFF, reg >> 8])
        read = i2c_msg.read(self.address, count)
        self.bus.i2c_rdwr(write, read)
        return list(read)

    def _write(self, reg, value):
        self._select_channel()
        self.bus.i2c_rdwr(i2c_msg.write(self.address, [reg & 0xFF, reg >> 8, value]))

    def auto_mode(self):
        """Scan continuously on its own; for testing a scanner from this file."""
        self._write(MODE_REG, AUTO_MODE)

    def manual_mode(self):
        """Stay idle until start() is called."""
        self._write(MODE_REG, MANUAL_MODE)

    def start(self):
        """Press the trigger: decode, retrying, until stop(). Manual mode only. Ignores the old code."""
        self._old_code = self._current_code()  # clearing the status doesn't remove it, so remember it and skip it
        self._write(STATUS_REG, 0)
        self._write(TRIGGER_REG, 1)

    def stop(self):
        """Stop scanning (let go of the trigger)."""
        self._write(TRIGGER_REG, 0)

    def close(self):
        """Leave the scanner idle in its default mode, disconnect the mux, and release the bus."""
        try:
            self.stop()
            self._write(STATUS_REG, 0)  # drop any code nobody read
            self.manual_mode() 
            if self.mux_channel is not None:
                self.bus.write_byte(self.mux_address, 0)  # no channels selected
        except OSError:
            pass
        self.bus.close()

    def firmware_version(self):
        return self._read(VERSION_REG, 1)[0]

    def read_code(self):
        """The newly scanned code as text, or None if there isn't a new one."""
        code = self._current_code()
        if code is None:
            self._old_code = None  # the scanner cleared its result, so any code from now on is new
        elif code == self._old_code:
            return None
        return code

    def _current_code(self):
        """Whatever code the scanner is holding, old or new, or None."""
        if self._read(STATUS_REG, 1)[0] not in CODE_READY:
            return None
        low, high = self._read(LENGTH_REG, 2)
        length = min(low + high * 256, MAX_LENGTH)
        data = []
        for offset in range(0, length, CHUNK):
            data += self._read(DATA_REG + offset, min(CHUNK, length - offset))
        return bytes(data).decode("utf-8", errors="replace") or None

    def set_address(self, new_address):
        self._write(ADDRESS_REG, new_address)
        self.address = new_address


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bus", type=int, default=1)
    parser.add_argument("--address", type=lambda s: int(s, 0), default=DEFAULT_ADDRESS)
    parser.add_argument("--set-address", type=lambda s: int(s, 0))
    parser.add_argument("--mux-channel", type=int, help="0-7, if the unit is behind a TCA9548A")
    parser.add_argument("--mux-address", type=lambda s: int(s, 0), default=MUX_ADDRESS)
    parser.add_argument("--poll", type=float, default=0.1, help="seconds between checks for a scanned code")
    parser.add_argument("--debug", action="store_true", help="print the status and mode registers twice a second")
    args = parser.parse_args()

    unit = QRCodeUnit(args.bus, args.address, args.mux_channel, args.mux_address)
    print(f"Found unit at {args.address:#04x}, firmware {unit.firmware_version()}")
    if args.set_address:
        unit.set_address(args.set_address)
        time.sleep(0.1)
        print(f"Now at {unit.address:#04x}, firmware {unit.firmware_version()}")
        return

    unit.auto_mode()
    if args.debug:
        while True:
            length = unit._read(LENGTH_REG, 2)
            print(f"status={unit._read(STATUS_REG, 1)[0]} (1 or 2 = code ready)  mode={unit._read(MODE_REG, 1)[0]} (1 = manual)  length={length[0] + length[1] * 256}")
            time.sleep(0.5)
    print("Scan something (Ctrl-C to stop)")
    try:
        while True:
            code = unit.read_code()
            if code:
                print(code)
            time.sleep(args.poll)
    except KeyboardInterrupt:
        pass
    finally:
        unit.close()


if __name__ == "__main__":
    main()
