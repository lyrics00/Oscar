import cv2
import numpy as np
import os


def capture_image(camera_index=1):
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera.")
    cv2.waitKey(1000)  # let the camera warm up
    success, image = camera.read()
    camera.release()
    cv2.destroyAllWindows()
    if not success:
        raise RuntimeError("Could not read image from camera.")
    return image


def grabcut_segment(image, margin=0.1, iterations=5):
    """
    Segment the foreground via GrabCut (color-distribution graph cuts, not
    edges), seeded with a rectangle over the central portion of the frame.
    Returns (fg_mask, rect).
    """
    h, w = image.shape[:2]
    x0, y0 = int(w * margin), int(h * margin)
    x1, y1 = int(w * (1 - margin)), int(h * (1 - margin))
    rect = (x0, y0, x1 - x0, y1 - y0)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(image, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)

    # GC_BGD=0 (definite bg), GC_FGD=1 (definite fg),
    # GC_PR_BGD=2 / GC_PR_FGD=3 (probable bg/fg) - treat both foreground
    # labels as foreground.
    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return fg_mask, rect


def refine_with_edges(image, fg_mask, band_px=40, low_mult=0.5, high_mult=1.2):
    """
    Recover fine structure GrabCut's smoothness term erases (thin parts,
    gaps between adjacent pieces, e.g. individual keys on a keyring) by
    unioning the mask with Canny edges found in a band around its
    boundary - Canny is good at thin local structure but bad at fg/bg
    over a whole frame, so restricting it to near the mask GrabCut already
    found gets the best of both.
    """
    kernel = np.ones((2 * band_px + 1, 2 * band_px + 1), np.uint8)
    search_region = cv2.dilate(fg_mask, kernel)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    in_region = blurred[search_region > 0]
    v = np.median(in_region) if in_region.size else np.median(blurred)
    low = int(max(0, low_mult * v))
    high = int(min(255, high_mult * v))
    edges = cv2.Canny(blurred, low, high)
    edges_in_region = cv2.bitwise_and(edges, search_region)

    return cv2.bitwise_or(fg_mask, edges_in_region)

def detect_main_object(image, fg_mask, min_area=500):
    """
    Find the largest contour in the foreground mask and annotate it.

    Parameters:
    - image: numpy.ndarray, original BGR image to draw on.
    - fg_mask: numpy.ndarray, single-channel mask (255 = foreground).
    - min_area: int, minimum contour area (in pixels) to count as an object.

    Returns:
    - output: numpy.ndarray, copy of the image with the contour and label drawn.
    - objects: list of dict, detected object properties (empty if nothing passed min_area).
    """
    # Close small holes first, then open with a small kernel just to
    # remove speckle noise - a big open kernel would erase the same thin
    # detail refine_with_edges just recovered.
    close_kernel = np.ones((5, 5), np.uint8)
    open_kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    output = image.copy()
    objects = []
    if not contours:
        return output, objects

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < min_area:
        return output, objects

    x, y, w, h = cv2.boundingRect(contour)
    M = cv2.moments(contour)
    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
    objects.append({"contour": contour, "area": area, "bbox": (x, y, w, h), "center": (cx, cy)})

    cv2.drawContours(output, [contour], -1, (0, 255, 0), 2)
    cv2.putText(output, f"{int(area)}px", (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return output, objects


def main():
    image = capture_image()
    print("Image captured successfully.")

    fg_mask, rect = grabcut_segment(image)
    print(f"[debug] seed rect={rect}")
    print(f"[debug] foreground pixel count={cv2.countNonZero(fg_mask)}")

    refined_mask = refine_with_edges(image, fg_mask)
    print(f"[debug] refined foreground pixel count={cv2.countNonZero(refined_mask)}")

    output_image, objects = detect_main_object(image, refined_mask)
    for obj in objects:
        print(f"area={int(obj['area'])}px, center={obj['center']}")

    # Save intermediate stages to disk so they can be inspected without a display
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "grabcut")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "1_original.png"), image)
    cv2.imwrite(os.path.join(out_dir, "2_mask.png"), fg_mask)
    cv2.imwrite(os.path.join(out_dir, "2b_refined_mask.png"), refined_mask)
    cv2.imwrite(os.path.join(out_dir, "3_output.png"), output_image)
    print(f"[debug] wrote 1, 2, 2b, 3 PNGs to {out_dir}")

    # Display the results
    cv2.imshow('Original Image', image)
    cv2.imshow('Foreground Mask', fg_mask)
    cv2.imshow('Refined Mask', refined_mask)
    cv2.imshow('Output Image', output_image)
    cv2.waitKey(10000)  # Wait for 10 seconds before closing the windows
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
