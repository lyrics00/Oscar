"""
Shared by both pipelines: mask cleanup, size and color measurement, finding
the object by its difference from the backdrop, and saving each run.

Real-world size needs calibration: photograph a known-size reference (e.g. a
credit card, 3.370in wide) at the same distance, measure its pixel width, then
set PIXELS_PER_INCH = pixels_per_inch_from_reference(that_width, 3.370).
"""

import json
import os
import time

import cv2
import numpy as np

from segmentation import canny

PIXELS_PER_INCH = None
CAMERA_INDEX = 0 

# (name, hue_min, hue_max) in OpenCV HSV, hue range 0-179
COLOR_NAMES = [
    ("red", 0, 10),
    ("orange", 10, 25),
    ("yellow", 25, 35),
    ("green", 35, 85),
    ("cyan", 85, 100),
    ("blue", 100, 130),
    ("purple", 130, 150),
    ("magenta/pink", 150, 170),
    ("red", 170, 180),
]


def pixels_per_inch_from_reference(pixel_length, real_world_inches):
    return pixel_length / real_world_inches


# --- camera ------------------------------------------------------------------

def capture_image(camera_index=None, warmup_frames=30, timeout_s=5):
    """
    Grab a frame once the camera has warmed up. Reads right after opening often
    fail or come back dark, so keep reading (retrying failures) and return the
    last good frame. Raises if the camera won't open, never delivers a frame,
    or only delivers black frames (usually the wrong camera index).
    """
    camera_index = CAMERA_INDEX if camera_index is None else camera_index
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}.")

    image, good_frames = None, 0
    deadline = time.time() + timeout_s
    while good_frames < warmup_frames and time.time() < deadline:
        success, frame = camera.read()
        if success:
            image, good_frames = frame, good_frames + 1
        else:
            time.sleep(0.1)
    camera.release()

    if image is None:
        raise RuntimeError(
            f"Could not read image from camera {camera_index}. On macOS, allow camera access "
            "for the app running Python (Terminal/VS Code) in System Settings > Privacy & "
            "Security > Camera, and close anything else using the camera.")
    if image.mean() < 5:
        raise RuntimeError(f"Camera {camera_index} returned a black frame. Wrong camera? "
                           "Change CAMERA_INDEX in analysis/object_analysis.py.")
    return image


# --- masks -------------------------------------------------------------------

def solidify_mask(mask):
    """
    Fill the mask's holes and notches (labels, glare, see-through regions) with
    the convex hull of its largest blob. Overfills truly concave objects.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, [hull], -1, 255, thickness=cv2.FILLED)
    return solid


def extract_internal_details(image, object_mask, erode_px=8, low_mult=0.65, high_mult=1.3):
    """Auto-Canny (as in canny.py) restricted to the mask's eroded interior."""
    interior = cv2.erode(object_mask, np.ones((erode_px, erode_px), np.uint8))
    if cv2.countNonZero(interior) == 0:
        return np.zeros(object_mask.shape, dtype=np.uint8)

    preprocessed = canny.image_preprocessing(image)
    v = np.median(preprocessed[interior > 0])
    edges = cv2.Canny(preprocessed, int(max(0, low_mult * v)), int(min(255, high_mult * v)))
    return cv2.bitwise_and(edges, interior)


# --- measurement -------------------------------------------------------------

def measure_object(contour):
    """Area plus axis-aligned and oriented bounding boxes, in px (and inches if calibrated)."""
    area_px = cv2.contourArea(contour)
    x, y, bw, bh = cv2.boundingRect(contour)
    _, (rect_w, rect_h), angle = cv2.minAreaRect(contour)

    measurements = {
        "area_px": area_px,
        "bbox_px": (x, y, bw, bh),
        "oriented_size_px": (rect_w, rect_h),
        "oriented_angle_deg": angle,
    }
    if PIXELS_PER_INCH:
        measurements["area_in2"] = area_px / (PIXELS_PER_INCH ** 2)
        measurements["oriented_size_in"] = (rect_w / PIXELS_PER_INCH, rect_h / PIXELS_PER_INCH)
    return measurements


def name_color(hue):
    """Map a mean hue (OpenCV HSV, 0-179) to a basic color name."""
    for name, h0, h1 in COLOR_NAMES:
        if h0 <= hue < h1:
            return name
    return "unknown"


def classify_material_color(image, mask, erode_px=8,
                            clear_variance=1400, translucent_variance=350,
                            white_sat_max=45, white_val_min=160):
    """
    Label the surface clear, translucent, white, gray, black or a named hue,
    using color variance as a proxy for background showing through (high =
    clear). Thresholds are rough; printed packaging also reads as "clear".
    """
    interior = cv2.erode(mask, np.ones((erode_px, erode_px), np.uint8))
    if cv2.countNonZero(interior) == 0:
        interior = mask

    pixels_bgr = image[interior > 0].astype(np.float64)
    pixels_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[interior > 0].astype(np.float64)
    mean_h, mean_s, mean_v = pixels_hsv.mean(axis=0)
    variance = float(pixels_bgr.var(axis=0).sum())

    if variance >= clear_variance:
        category = "clear"
    elif variance >= translucent_variance and mean_s < white_sat_max + 20:
        category = "translucent/frosted"
    elif mean_s < white_sat_max:
        if mean_v >= white_val_min:
            category = "white"
        elif mean_v < 50:
            category = "black"
        else:
            category = "gray"
    else:
        category = name_color(mean_h)

    return {
        "category": category,
        "mean_bgr": tuple(round(c, 1) for c in pixels_bgr.mean(axis=0)),
        "mean_hsv": (round(mean_h, 1), round(mean_s, 1), round(mean_v, 1)),
        "color_variance": round(variance, 1),
    }


def analyze_object(image, mask, obj):
    """Measure and color-classify one detected object, print a summary, return the stats."""
    m = measure_object(obj["contour"])
    print(f"area={int(m['area_px'])}px^2, bbox={m['bbox_px']}, "
          f"oriented_size={m['oriented_size_px'][0]:.0f}x{m['oriented_size_px'][1]:.0f}px "
          f"@ {m['oriented_angle_deg']:.1f} deg, center={obj['center']}")
    if PIXELS_PER_INCH:
        print(f"  area={m['area_in2']:.2f} in^2, "
              f"oriented_size={m['oriented_size_in'][0]:.2f}x{m['oriented_size_in'][1]:.2f} in")
    else:
        print("  (set PIXELS_PER_INCH in object_analysis.py to also report real-world size)")

    color = classify_material_color(image, mask)
    print(f"  color={color['category']} (mean_hsv={color['mean_hsv']}, "
          f"variance={color['color_variance']})")
    return {"center": obj["center"], **m, "color": color}


# --- finding the object without a detector ----------------------------------

def box_from_backdrop(image, chroma_thresh=15, min_area_frac=0.005, refine=True):
    """
    Find the object as whatever differs in color from the backdrop: chroma
    (Lab a/b, ignoring brightness) far from the frame's median, which is the
    backdrop while it fills over half the frame. refine=True seeds GrabCut with
    the result before taking the box.

    Returns ((x0, y0, x1, y1), fg_mask), or (None, fg_mask) if nothing differs.
    """
    h, w = image.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 4), cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[..., 1:]
    dist = np.linalg.norm(ab - np.median(ab.reshape(-1, 2), axis=0), axis=2)

    seed = ((dist > chroma_thresh) * 255).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

    def largest_blob_box(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) < min_area_frac * h * w:
            return None
        x, y, bw, bh = cv2.boundingRect(biggest)
        return (x, y, x + bw, y + bh)

    seed_box = largest_blob_box(seed)
    if seed_box is None or not refine:
        return seed_box, seed

    # Far from the backdrop = foreground, near-identical = background, rest by graph cut
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[seed > 0] = cv2.GC_PR_FGD
    gc[dist < chroma_thresh / 3] = cv2.GC_BGD
    gc[cv2.erode(seed, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_FGD
    cv2.grabCut(image, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    fg_mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    return largest_blob_box(fg_mask) or seed_box, fg_mask


# --- recording ---------------------------------------------------------------

def save_record(record_dir, latest_dir, images, meta):
    """Write the images and meta.json to record_dir, and the images again to latest_dir (overwritten each run)."""
    os.makedirs(record_dir, exist_ok=True)
    os.makedirs(latest_dir, exist_ok=True)
    for name, img in images.items():
        cv2.imwrite(os.path.join(record_dir, name), img)
        cv2.imwrite(os.path.join(latest_dir, name), img)
    with open(os.path.join(record_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
