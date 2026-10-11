"""
Run the trained YOLO detector on a live camera shot and save the annotated
result. Run from the project root: python -m detection.yolo_pretrained_test
"""

import os
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets this file run directly

from analysis.object_analysis import capture_image


def detect_objects(image, model, conf=0.25):
    """
    Run the detector. Returns (annotated image, [(class_name, confidence,
    xyxy bbox)]). conf is kept low so marginal guesses show up too.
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
    image = capture_image()
    print("Image captured successfully.")

    model = YOLO("runs/detect/waste_yolo26n/weights/best.pt") 
    print(f"[debug] model knows {len(model.names)} classes: {list(model.names.values())}")

    output_image, detections = detect_objects(image, model)

    if not detections:
        print("No objects detected at all - either nothing in frame matches a "
              "COCO class, or confidence was too low even at the lowered threshold.")
    for name, confidence, bbox in detections:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        print(f"{name} ({confidence:.2f}) bbox=({x1},{y1},{x2},{y2})")

    # Save intermediate stages to disk so they can be inspected without a display
    out_dir = os.path.join("output", "yolo")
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
