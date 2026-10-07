"""
Test a pretrained YOLO (COCO, 80 classes) against a live camera shot
before deciding whether custom training is actually needed. COCO has
"bottle" but no "plastic bag"/"box"/"container" - this makes that gap
visible empirically rather than assuming it either way.

Setup: same as sam_segment.py (`pip install ultralytics`). Uses
yolov8n.pt (~6MB), auto-downloads on first run.
"""

import cv2
import os
from ultralytics import YOLO

import grabcut  # reuse capture_image()


def detect_objects(image, model, conf=0.25):
    """
    Run the pretrained detector and return both the annotated image and a
    plain list of (class_name, confidence, bbox) - conf is deliberately
    kept low (YOLO's default is often 0.25-0.5) so we can see marginal/
    low-confidence guesses too, not just the model's most confident calls,
    since we're trying to find out what it does and doesn't recognize.
    """
    results = model(image, conf=conf, verbose=False)
    output = results[0].plot()  # ultralytics' own box+label drawing

    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        name = model.names[cls_id]
        confidence = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()
        detections.append((name, confidence, xyxy))
    return output, detections


def main():
    image = grabcut.capture_image()
    print("Image captured successfully.")

    model = YOLO(r"runs/detect/waste_yolo26n/weights/best.pt")  # downloads automatically on first run
    print(f"[debug] model knows {len(model.names)} classes: {list(model.names.values())}")

    output_image, detections = detect_objects(image, model)

    if not detections:
        print("No objects detected at all - either nothing in frame matches a "
              "COCO class, or confidence was too low even at the lowered threshold.")
    for name, confidence, bbox in detections:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        print(f"{name} ({confidence:.2f}) bbox=({x1},{y1},{x2},{y2})")

    # Save intermediate stages to disk so they can be inspected without a display
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "yolo")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "1_original.png"), image)
    cv2.imwrite(os.path.join(out_dir, "2_output.png"), output_image)
    print(f"[debug] wrote 1, 2 PNGs to {out_dir}")

    # Display the results
    cv2.imshow('Original Image', image)
    cv2.imshow('Output Image', output_image)
    cv2.waitKey(10000)  # Wait for 10 seconds before closing the windows
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
