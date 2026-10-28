"""
Turn a photo of a retail barcode (UPC-A / EAN-13) into a clean, redrawn one.

Three steps:
  1. READ   - OpenCV finds the barcode in the photo and gives back its digits.
  2. ENCODE - the digits are turned into bars using the standard UPC/EAN tables.
  3. DRAW   - the bars and the digits underneath are drawn by hand.

Run from the project root:
    python -m analysis.barcode_render photo.jpg
    python -m analysis.barcode_render photo.jpg --out my_barcode.jpg --show
Each run is saved as the next numbered file in barcode_data/output/.
"""

import argparse
import os
import re

import cv2
import numpy as np

OUT_DIR = "barcode_data/output"

# How each digit 0-9 looks as 7 modules (1 = bar, 0 = space) in the left half.
L_CODES = ["0001101", "0011001", "0010011", "0111101", "0100011",
           "0110001", "0101111", "0111011", "0110111", "0001011"]
# The right half is the left half with bars and spaces swapped.
R_CODES = ["".join("1" if c == "0" else "0" for c in code) for code in L_CODES]
# EAN-13 hides its first digit in which left digits are flipped (G) rather than L.
G_CODES = [code[::-1] for code in R_CODES]
PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
          "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


# --- 1. read -----------------------------------------------------------------

def read_digits(image):
    """Return the barcode's digits as a 13-digit EAN string (UPC-A gets a leading 0), or None."""
    digits, *_ = cv2.barcode_BarcodeDetector().detectAndDecode(image)
    if not digits.isdigit() or len(digits) not in (12, 13):
        return None
    return digits.zfill(13)


# --- 2. encode ---------------------------------------------------------------

def encode(digits):
    """13 digits -> 95 modules: start guard, 6 left digits, middle guard, 6 right digits, end guard."""
    kinds = PARITY[int(digits[0])]
    left = "".join((L_CODES if kind == "L" else G_CODES)[int(d)] for kind, d in zip(kinds, digits[1:7]))
    right = "".join(R_CODES[int(d)] for d in digits[7:])
    return [int(bit) for bit in "101" + left + "01010" + right + "101"]


# --- 3. draw -----------------------------------------------------------------

def render(modules, digits, module_px=4, height_px=160, quiet_zone=10, margin_px=12):
    """Bars on white with the digits underneath (UPC-A layout if the number starts with 0)."""
    text_px = module_px * 11
    width = (len(modules) + 2 * quiet_zone) * module_px
    img = np.full((height_px + text_px + 2 * margin_px, width + 2 * margin_px), 255, np.uint8)
    x_of = lambda module: margin_px + (quiet_zone + module) * module_px  # left edge of a module

    for i, bar in enumerate(modules):
        if bar:
            img[margin_px:margin_px + height_px, x_of(i):x_of(i) + module_px] = 0

    scale, thick = module_px * 0.2, max(1, module_px // 3)
    y = margin_px + height_px + int(text_px * 0.85)

    def put(text, first_module, last_module):  # centered between two module positions
        (text_w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
        x = (x_of(first_module) + x_of(last_module)) // 2 - text_w // 2
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, 0, thick, cv2.LINE_AA)

    if digits[0] == "0":  # UPC-A: 1 digit | 5 digits | 5 digits | 1 digit
        put(digits[1], -quiet_zone, 0)
        put(digits[2:7], 3, 45)
        put(digits[7:12], 50, 92)
        put(digits[12], 95, 95 + quiet_zone)
    else:                 # EAN-13: 1 digit | 6 digits | 6 digits
        put(digits[0], -quiet_zone, 0)
        put(digits[1:7], 3, 45)
        put(digits[7:], 50, 92)
    return img


# --- saving ------------------------------------------------------------------

def next_numbered_path(out_dir):
    """barcode_rendered_001.jpg, _002.jpg, ... one past the highest number already in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    taken = [int(m.group(1)) for f in os.listdir(out_dir)
             if (m := re.fullmatch(r"barcode_rendered_(\d+)\.jpg", f))]
    return os.path.join(out_dir, f"barcode_rendered_{max(taken, default=0) + 1:03d}.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="photo containing a barcode")
    ap.add_argument("--out-dir", default=OUT_DIR, help="history folder; each run is saved as the next number")
    ap.add_argument("--out", help="write to exactly this path instead (overwrites)")
    ap.add_argument("--module-px", type=int, default=4, help="width of the narrowest bar in the output")
    ap.add_argument("--height", type=int, default=160)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"could not read {args.image}")
    digits = read_digits(image)
    if digits is None:
        raise SystemExit("no UPC-A / EAN-13 barcode could be read from the photo")
    print(f"read {digits}")

    out = render(encode(digits), digits, args.module_px, args.height)
    path = args.out or next_numbered_path(args.out_dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 100])
    print(f"wrote {path}")
    if args.show:
        cv2.imshow("rendered barcode", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
