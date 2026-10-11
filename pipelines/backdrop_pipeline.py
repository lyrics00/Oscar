"""
Detection with no trained detector: the object is whatever differs in color
from the fixed cardboard backdrop. Backdrop difference finds it, SAM outlines
it, and zero-shot CLIP names it. Reports "no object" if nothing differs.

Weak spots: brown/tan objects and clear plastic barely differ from the
cardboard, and the backdrop must fill over half the frame.

Run from the project root: python -m pipelines.backdrop_pipeline
Each run is saved to output/backdrop/history/<timestamp>/ and mirrored to
output/backdrop/. Needs `pip install ultralytics transformers`.
"""

import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from ultralytics import SAM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets this file run directly

from analysis import object_analysis as oa
from segmentation import grabcut, sam_segment

CLIP_NAME = "openai/clip-vit-base-patch32"
SAM_WEIGHTS = "sam_b.pt"
OUT_DIR = Path("output/backdrop")
MIN_CLASS_CONFIDENCE = 0.35  # below this the top class is a guess -> "reject"

# The YOLO model's classes, minus cardboard (the backdrop here)
PROMPTS = {
    "food_waste": [
        "a photo of food waste",
        "a photo of leftover food",
        "a photo of a fruit or vegetable peel",
    ],
    "plastic_bottle": [
        "a photo of a plastic bottle",
        "a photo of a plastic water bottle",
        "a photo of a squeeze bottle of sauce",
        "a photo of a plastic milk jug",
    ],
    "plastic_bag": [
        "a photo of a plastic bag",
        "a photo of a crumpled plastic shopping bag",
    ],
    "chip_bag": [
        "a photo of a bag of chips",
        "a photo of a crumpled snack bag",
        "a photo of an empty chip bag",
    ],
    "plastic_plate": [
        "a photo of a plastic plate",
        "a photo of a disposable plastic plate",
    ],
    "plastic_container": [
        "a photo of a plastic food container",
        "a photo of a plastic takeout box",
        "a photo of a plastic cup",
        "a photo of a yogurt cup",
    ],
}


def classify_crop(image, mask, clip, device):
    """
    Zero-shot CLIP on the object's crop (background grayed out). Returns
    (class, confidence, ranked scores); below MIN_CLASS_CONFIDENCE the class
    is "reject".
    """
    model, processor = clip
    x, y, w, h = cv2.boundingRect(mask)
    crop = np.where(mask[y:y + h, x:x + w, None] > 0, image[y:y + h, x:x + w], 128).astype(np.uint8)

    texts = [t for ts in PROMPTS.values() for t in ts]
    owners = [cls for cls, ts in PROMPTS.items() for _ in ts]
    with torch.no_grad():
        inputs = processor(text=texts, images=Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
                           return_tensors="pt", padding=True).to(device)
        probs = model(**inputs).logits_per_image[0].softmax(dim=-1).cpu().numpy()

    scores = dict.fromkeys(PROMPTS, 0.0)
    for p, cls in zip(probs, owners):
        scores[cls] += float(p)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best, confidence = ranked[0]
    return (best if confidence >= MIN_CLASS_CONFIDENCE else "reject"), confidence, ranked


def main():
    image = oa.capture_image()
    print("Image captured successfully.")

    meta = {"timestamp": datetime.now().isoformat(timespec="seconds"), "method": "backdrop"}
    images = {"1_original.png": image}

    box, backdrop_mask = oa.box_from_backdrop(image, refine=False)
    images["2a_backdrop_mask.png"] = backdrop_mask
    meta["prompt_box"] = [int(v) for v in box] if box is not None else None

    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    output_image, objects = image.copy(), []
    if box is None:
        print("Nothing differs from the backdrop - no object detected")
    else:
        print(f"Backdrop difference found bbox={list(box)}")
        raw_mask = sam_segment.sam_segment(image, SAM(SAM_WEIGHTS), box=box)
        images["2_sam_mask.png"] = raw_mask
        mask = oa.solidify_mask(raw_mask)
        output_image, objects = grabcut.detect_main_object(image, mask)

    meta["objects"] = []
    if objects:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip = (CLIPModel.from_pretrained(CLIP_NAME).eval().to(device), CLIPProcessor.from_pretrained(CLIP_NAME))
    for obj in objects:
        stats = oa.analyze_object(image, mask, obj)
        label, confidence, ranked = classify_crop(image, mask, clip, device)
        print(f"  class={label} ({confidence:.2f}; next: {ranked[1][0]} {ranked[1][1]:.2f})")

        x, y = stats["bbox_px"][:2]
        cv2.putText(output_image, f"{label} {confidence:.2f}", (x, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        meta["objects"].append({**stats, "class": label, "class_confidence": round(confidence, 3),
                                "class_scores": {k: round(v, 3) for k, v in ranked}})

    record_dir = OUT_DIR / "history" / datetime.now().strftime("%Y%m%d_%H%M%S")
    images.update({"3_solid_mask.png": mask, "5_output.png": output_image})
    oa.save_record(record_dir, OUT_DIR, images, meta)
    print(f"Saved {len(images)} images + meta.json to {record_dir} (latest copies in {OUT_DIR})")

    cv2.imshow("Original Image", image)
    cv2.imshow("Output Image", output_image)
    cv2.waitKey(10000)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
