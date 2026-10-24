"""
YOLO -> SAM pipeline: YOLO picks the object, SAM outlines it, Canny pulls out
detail inside the mask, and size is measured. If YOLO finds
nothing, the backdrop color difference locates the object instead.

Run from the project root: python -m pipelines.integrated_detection
Each run is saved to output/integrated/history/<timestamp>/ and mirrored to
output/integrated/. For a pipeline with no trained detector, see
backdrop_pipeline.py.
"""

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM, YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets this file run directly

from analysis import object_analysis as oa
from detection import yolo_pretrained_test
from segmentation import sam_segment

YOLO_WEIGHTS = "runs/detect/waste_yolo26n/weights/best.pt"
SAM_WEIGHTS = "sam_b.pt"
OUT_DIR = Path("output/integrated")
# The model also detects the box walls as "cardboard", often more confidently
# than the real object. Never prompt SAM with them.
IGNORE_CLASSES = {"cardboard"}


def find_prompt_box(image, meta, images, yolo):
    """
    The box to prompt SAM with: YOLO's most confident non-backdrop detection,
    else the backdrop-difference fallback. Returns None if neither finds
    anything. Records what happened in meta and the debug images.
    """
    annotated, detections = yolo_pretrained_test.detect_objects(image, yolo)
    images["0_yolo.png"] = annotated
    meta["yolo_detections"] = [
        {"class": name, "confidence": round(conf, 3), "bbox": [int(v) for v in bbox]}
        for name, conf, bbox in detections
    ]

    detections = [d for d in detections if d[0] not in IGNORE_CLASSES]
    if detections:
        name, conf, box = max(detections, key=lambda d: d[1])
        meta.update(method="yolo", yolo_class=name, yolo_confidence=round(conf, 3))
        print(f"YOLO picked {name} ({conf:.2f}) bbox={[int(v) for v in box]}")
        return box

    print("YOLO found nothing, falling back to backdrop color difference + GrabCut")
    box, grabcut_mask = oa.box_from_backdrop(image)
    images["2a_grabcut_mask.png"] = grabcut_mask
    meta["method"] = "backdrop_grabcut" if box else "none"
    print(f"backdrop/GrabCut proposed bbox={list(box)}" if box
          else "nothing differs from the backdrop - no object detected")
    return box


def load_models():
    return YOLO(YOLO_WEIGHTS), SAM(SAM_WEIGHTS)


def process(image, models):
    """Run the pipeline on one frame. Returns (images, meta); images["5_output.png"] is the annotated result."""
    yolo, sam = models
    meta = {"timestamp": datetime.now().isoformat(timespec="seconds")}
    images = {"1_original.png": image}

    box = find_prompt_box(image, meta, images, yolo)
    meta["prompt_box"] = [int(v) for v in box] if box is not None else None

    if box is None:
        # SAM's central-box default would just outline the backdrop
        raw_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    else:
        raw_mask = sam_segment.sam_segment(image, sam, box=box)
    mask = oa.solidify_mask(raw_mask)
    output_image, objects = oa.detect_main_object(image, mask)

    internal_edges = np.zeros(mask.shape, dtype=np.uint8)
    meta["objects"] = []
    for obj in objects:
        internal_edges = oa.extract_internal_details(image, mask)
        output_image[internal_edges > 0] = (255, 255, 0)
        meta["objects"].append(oa.analyze_object(image, obj))

    images.update({
        "2_sam_mask.png": raw_mask,
        "3_solid_mask.png": mask,
        "4_internal_edges.png": internal_edges,
        "5_output.png": output_image,
    })
    return images, meta


def main():
    image = oa.capture_image()
    print("Image captured successfully.")

    images, meta = process(image, load_models())
    mask, internal_edges, output_image = images["3_solid_mask.png"], images["4_internal_edges.png"], images["5_output.png"]

    record_dir = OUT_DIR / "history" / datetime.now().strftime("%Y%m%d_%H%M%S")
    oa.save_record(record_dir, OUT_DIR, images, meta)
    print(f"Saved {len(images)} images + meta.json to {record_dir} (latest copies in {OUT_DIR})")

    cv2.imshow("Original Image", image)
    cv2.imshow("SAM Mask", mask)
    cv2.imshow("Internal Edges", internal_edges)
    cv2.imshow("Output Image", output_image)
    cv2.waitKey(10000)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
