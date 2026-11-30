"""
Turn a photo of a retail barcode (UPC-A / EAN-13) into a clean, redrawn one.

Three steps:
  1. READ   - OpenCV finds the barcode in the photo and gives back its digits.
  2. ENCODE - the digits are turned into bars using the standard UPC/EAN tables.
  3. DRAW   - the bars and the digits underneath are drawn by hand.

Run from the project root:
    python -m analysis.barcode_render --image photo.jpg
    python -m analysis.barcode_render --image photo.jpg --out my_barcode.jpg --show
    python -m analysis.barcode_render --image barcode_data/input    # every photo in a folder
    python -m analysis.barcode_render --custom 200000041311         # draw digits you choose
    python -m analysis.barcode_render --random                      # draw a made-up valid code
A single photo is saved as the next numbered file in barcode_data/output/. With a folder, each
result keeps its photo's name (chips.png -> chips.jpg, overwriting an earlier one); photos that
can't be read are reported and skipped, and the exit status is 1 if any failed.
"""

import argparse
import os
import re
import random


import cv2
import numpy as np

OUT_DIR = "barcode_data/output"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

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

def check_digit_ok(digits):
    """EAN-13 check: digits weighted 1,3,1,3,... from the left must sum to a multiple of 10."""
    return sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(digits)) % 10 == 0


def read_digits(image):
    """Return the barcode's digits as a 13-digit EAN string (UPC-A gets a leading 0), or None.
    A misread whose check digit doesn't add up is rejected."""
    digits, *_ = cv2.barcode_BarcodeDetector().detectAndDecode(image)
    if not digits.isdigit() or len(digits) not in (12, 13):
        return None
    digits = digits.zfill(13)
    return digits if check_digit_ok(digits) else None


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


def find_images(directory):
    """The image files directly inside directory (not subfolders), sorted by name."""
    return sorted(os.path.join(directory, f) for f in os.listdir(directory)
                  if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS)


def render_file(photo, args, path=None):
    """Read one photo, redraw its barcode and save it to path (default: --out, else the next number in
    --out-dir). Returns True on success, else prints why and returns False."""
    image = cv2.imread(photo)
    if image is None:
        print(f"{photo}: could not read the image")
        return False
    digits = read_digits(image)
    if digits is None:
        print(f"{photo}: no UPC-A / EAN-13 barcode could be read from the photo")
        return False
    print(f"{photo}: read {digits}")

    return render_id(photo, args, path, digits)

def render_id(photo, args, path, digits):
    """Redraw a barcode from its digits and save it to path (default: --out, else the next number in
    --out-dir). Returns True on success, else prints why and returns False."""
    out = render(encode(digits), digits, args.module_px, args.height)
    path = path or args.out or next_numbered_path(args.out_dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 100])
    print(f"{photo}: wrote {path}")
    if args.show:
        cv2.imshow("rendered barcode", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return True
def generate_random_id():
    """Generate a random valid EAN-13 / UPC-A code as a string of 13 digits."""
    digits = [2, *(random.randint(0, 9) for _ in range(11))] # first digit 2 to prevent conflict with real UPC-A codes.
    check_digit = (10 - sum(d * (3 if i % 2 else 1) for i, d in enumerate(digits)) % 10) % 10
    digits.append(check_digit)
    return "".join(str(d) for d in digits)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="photo containing a barcode, or a folder of photos")
    ap.add_argument("--out-dir", default=OUT_DIR, help="history folder; each run is saved as the next number")
    ap.add_argument("--out", help="write to exactly this path instead (overwrites); single photo only")
    ap.add_argument("--module-px", type=int, default=4, help="width of the narrowest bar in the output")
    ap.add_argument("--height", type=int, default=160)
    ap.add_argument("--show", action="store_true", help="show each result; press a key to continue")
    ap.add_argument("--quiet", action="store_true", help="don't print anything except errors")
    ap.add_argument("--custom", help="input custom EAN-13 / UPC-A digits instead of reading a photo (for items without dedicated barcodes)")
    ap.add_argument("--random", "--rand", action="store_true", help="generate a random valid EAN-13 / UPC-A code instead of reading a photo")
    args = ap.parse_args()

    if args.custom is not None:
        if not re.fullmatch(r"\d{12,13}", args.custom):
            raise SystemExit(f"--custom must be 12 or 13 digits, not {args.custom}")
        if not check_digit_ok(args.custom.zfill(13)):
            raise SystemExit(f"--custom {args.custom} has an invalid check digit")
        render_id("custom ID", args, args.out, args.custom.zfill(13))
        return
    if args.random:
        digits = generate_random_id()
        print(f"random code: {digits}")  # you need this number for barcode_items.json
        render_id("random ID", args, args.out, digits)
        return
    if args.image is None:
        ap.error("give --image (a photo or a folder of photos), --custom DIGITS or --random")
    if not os.path.isdir(args.image):
        if not render_file(args.image, args):
            raise SystemExit(1)
        return

    if args.out:
        raise SystemExit("--out names one file, so it can't be used with a folder; use --out-dir instead")
    photos = find_images(args.image)
    if not photos:
        raise SystemExit(f"no images ({', '.join(sorted(IMAGE_EXTENSIONS))}) found in {args.image}")
    done, used = 0, set()
    for photo in photos:  
        name = os.path.splitext(os.path.basename(photo))[0] + ".jpg"  # same name as the photo
        if name in used:  # e.g. chips.png and chips.jpg
            print(f"{photo}: skipped, another photo in this folder already produced {name}")
            continue
        used.add(name)
        done += render_file(photo, args, os.path.join(args.out_dir, name))
    print(f"rendered {done} of {len(photos)} photos")
    if done < len(photos):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
