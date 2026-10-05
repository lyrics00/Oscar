"""
Segment the main object using a pretrained Segment Anything (SAM) model
instead of hand-engineered pixel statistics - isn't thrown off by glare,
transparency, or thin/complex structure the way canny.py / grabcut.py are.

Setup: `pip install ultralytics` (pulls in torch too). First run
auto-downloads sam_b.pt (~375MB). Too heavy/slow? Swap for
FastSAM("FastSAM-s.pt"), ~23MB, same prompt interface, lower quality.
"""

import cv2
import numpy as np
import os
from ultralytics import SAM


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


def sam_segment(image, model, margin=0.1):
    """
    Segment via SAM, prompted with a box over the central portion of the
    frame (a box disambiguates intended extent better than a single point,
    which SAM can read as "just this button"). Keeps the largest mask if
    several come back, and retries once with a center-point prompt if the
    box prompt returns nothing (happens occasionally even when the object
    is well inside the box - a low-confidence result filtered internally).

    Returns fg_mask: uint8 array, 255 where SAM predicted the object.
    """
    h, w = image.shape[:2]
    x0, y0 = int(w * margin), int(h * margin)
    x1, y1 = int(w * (1 - margin)), int(h * (1 - margin))
    box = [[x0, y0, x1, y1]]
    results = model(image, bboxes=box, verbose=False)

    def is_empty(r):
        return not r or r[0].masks is None or len(r[0].masks.data) == 0

    if is_empty(results):
        print("[debug] SAM returned no mask for the box prompt, retrying with a center point")
        center_point = [[(x0 + x1) // 2, (y0 + y1) // 2]]
        results = model(image, points=center_point, labels=[1], verbose=False)

    if is_empty(results):
        print("[debug] SAM returned no mask for either prompt")
        return np.zeros((h, w), dtype=np.uint8)

    masks = results[0].masks.data.cpu().numpy()
    areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
    mask = masks[np.argmax(areas)]
    mask = (mask * 255).astype(np.uint8)
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def detect_main_object(image, fg_mask, min_area=500):
    """
    Find the largest contour in the foreground mask and annotate it.

    Returns:
    - output: numpy.ndarray, copy of the image with the contour and label drawn.
    - objects: list of dict, detected object properties (empty if nothing passed min_area).
    """
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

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

    model = SAM("sam_b.pt")  # downloads automatically on first run
    fg_mask = sam_segment(image, model)
    print(f"[debug] foreground pixel count={cv2.countNonZero(fg_mask)}")

    output_image, objects = detect_main_object(image, fg_mask)
    for obj in objects:
        print(f"area={int(obj['area'])}px, center={obj['center']}")

    # Save intermediate stages to disk so they can be inspected without a display
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "sam")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "1_original.png"), image)
    cv2.imwrite(os.path.join(out_dir, "2_mask.png"), fg_mask)
    cv2.imwrite(os.path.join(out_dir, "3_output.png"), output_image)
    print(f"[debug] wrote 1..3 PNGs to {out_dir}")

    # Display the results
    cv2.imshow('Original Image', image)
    cv2.imshow('Foreground Mask', fg_mask)
    cv2.imshow('Output Image', output_image)
    cv2.waitKey(10000)  # Wait for 10 seconds before closing the windows
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
