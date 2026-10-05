"""
Integrates canny.py/grabcut.py/sam_segment.py into one pipeline: SAM gives
the main object boundary (the most reliable of the three - GrabCut was
tried as a cross-check but dropped, it was pure noise on harder objects),
then Canny restricted to the mask's interior pulls out fine detail (labels,
seams, lens rims). Also estimates size in pixels, and in real-world units
if PIXELS_PER_INCH is calibrated (see pixels_per_inch_from_reference).

Setup: same as sam_segment.py (`pip install ultralytics`).
"""

import cv2
import numpy as np
import os
from ultralytics import SAM

import canny
import grabcut  # only for capture_image/detect_main_object - generic helpers, not GrabCut-specific
import sam_segment

# No way to recover real-world scale from pixels alone. To calibrate:
# photograph a known-size reference (e.g. a credit card, 3.370in wide) at
# the same distance/zoom, measure its pixel width in the debug PNG, then
# set PIXELS_PER_INCH = pixels_per_inch_from_reference(that_width, 3.370).
PIXELS_PER_INCH = None


def pixels_per_inch_from_reference(pixel_length, real_world_inches):
    """Compute a pixels-per-inch scale factor from one reference measurement."""
    return pixel_length / real_world_inches


def extract_internal_details(image, object_mask, erode_px=8, low_mult=0.65, high_mult=1.3):
    """
    Canny restricted to the object's interior (eroded inward by erode_px so
    its own silhouette doesn't dominate), thresholded off just this
    region's median - same auto-Canny heuristic as canny.py, scoped tighter.
    """
    kernel = np.ones((erode_px, erode_px), np.uint8)
    interior = cv2.erode(object_mask, kernel)
    if cv2.countNonZero(interior) == 0:
        return np.zeros(object_mask.shape, dtype=np.uint8)

    preprocessed = canny.image_preprocessing(image)
    v = np.median(preprocessed[interior > 0])
    low = int(max(0, low_mult * v))
    high = int(min(255, high_mult * v))
    edges = cv2.Canny(preprocessed, low, high)
    return cv2.bitwise_and(edges, interior)


COLOR_NAMES = [
    # (name, hue_min, hue_max) in OpenCV HSV, hue range 0-179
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
    Classify the object's surface as clear, translucent/frosted, white,
    gray, black, or a named hue, based on how much background color shows
    through its mask: clear = background passes through almost unfiltered
    (high variance), translucent = muted/scattered (moderate variance, low
    saturation), opaque = uniform color (low variance). Thresholds are
    heuristic starting points - tune using the returned raw stats against
    a few known test shots (a clear bottle, a milk jug, a solid object).
    """
    kernel = np.ones((erode_px, erode_px), np.uint8)
    interior = cv2.erode(mask, kernel)
    if cv2.countNonZero(interior) == 0:
        interior = mask

    pixels_bgr = image[interior > 0].astype(np.float64)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pixels_hsv = hsv[interior > 0].astype(np.float64)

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

def measure_object(contour):
    """
    Derive size stats from a contour: area, axis-aligned bounding box, and
    the tighter oriented (min-area) bounding box - more meaningful than an
    axis-aligned box when the object is tilted in frame, which it was in
    every test shot so far. All in pixels; converted to inches too if
    PIXELS_PER_INCH has been calibrated.
    """
    area_px = cv2.contourArea(contour)
    x, y, bw, bh = cv2.boundingRect(contour)
    (rect_cx, rect_cy), (rect_w, rect_h), angle = cv2.minAreaRect(contour)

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


def main():
    image = grabcut.capture_image()
    print("Image captured successfully.")

    model = SAM("sam_b.pt")  # downloads automatically on first run
    sam_mask = sam_segment.sam_segment(image, model)
    print(f"[debug] SAM foreground pixel count={cv2.countNonZero(sam_mask)}")

    output_image, objects = grabcut.detect_main_object(image, sam_mask)

    internal_edges = np.zeros(sam_mask.shape, dtype=np.uint8)
    for obj in objects:
        internal_edges = extract_internal_details(image, sam_mask)
        output_image[internal_edges > 0] = (255, 255, 0)  # cyan overlay for internal detail

        m = measure_object(obj["contour"])
        print(f"area={int(m['area_px'])}px^2, bbox={m['bbox_px']}, "
              f"oriented_size={m['oriented_size_px'][0]:.0f}x{m['oriented_size_px'][1]:.0f}px "
              f"@ {m['oriented_angle_deg']:.1f} deg, center={obj['center']}")
        if PIXELS_PER_INCH:
            print(f"  area={m['area_in2']:.2f} in^2, "
                  f"oriented_size={m['oriented_size_in'][0]:.2f}x{m['oriented_size_in'][1]:.2f} in")
        else:
            print("  (set PIXELS_PER_INCH at the top of this file to also report real-world size)")

        color = classify_material_color(image, sam_mask)
        print(f"  color={color['category']} (mean_hsv={color['mean_hsv']}, "
              f"variance={color['color_variance']})")
    print(f"[debug] internal detail edge pixel count={cv2.countNonZero(internal_edges)}")

    # Save intermediate stages to disk so they can be inspected without a display
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "integrated")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "1_original.png"), image)
    cv2.imwrite(os.path.join(out_dir, "2_sam_mask.png"), sam_mask)
    cv2.imwrite(os.path.join(out_dir, "4_internal_edges.png"), internal_edges)
    cv2.imwrite(os.path.join(out_dir, "5_output.png"), output_image)
    print(f"[debug] wrote 1,2,4,5 PNGs to {out_dir}")

    # Display the results
    cv2.imshow('Original Image', image)
    cv2.imshow('SAM Mask', sam_mask)
    cv2.imshow('Internal Edges', internal_edges)
    cv2.imshow('Output Image', output_image)
    cv2.waitKey(10000)  # Wait for 10 seconds before closing the windows
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
