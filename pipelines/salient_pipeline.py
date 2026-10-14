"""
Detection with no trained detector: a salient-object model (isnet) outlines
the main foreground object, and its mask is measured directly - no SAM, so
it's fast. Reports "no object" if nothing stands out.

Weak spots: it outlines everything in the foreground (e.g. a hand holding the
object) and can't tell several objects apart.

Run from the project root: python -m pipelines.salient_pipeline
Each run is saved to output/salient/history/<timestamp>/ and mirrored to
output/salient/. Needs `pip install "rembg[cpu]"`.
"""

import sys
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets this file run directly

from analysis import object_analysis as oa
from segmentation import salient

OUT_DIR = Path("output/salient")


def main():
    image = oa.capture_image()
    print("Image captured successfully.")

    mask = salient.salient_mask(image, salient.load_session())
    output_image, objects = oa.detect_main_object(image, mask)
    print("Object outlined" if objects else "Nothing stands out - no object detected")

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "method": "salient",
        "objects": [oa.analyze_object(obj) for obj in objects],
    }
    images = {"1_original.png": image, "2_salient_mask.png": mask, "5_output.png": output_image}

    record_dir = OUT_DIR / "history" / datetime.now().strftime("%Y%m%d_%H%M%S")
    oa.save_record(record_dir, OUT_DIR, images, meta)
    print(f"Saved {len(images)} images + meta.json to {record_dir} (latest copies in {OUT_DIR})")

    cv2.imshow("Original Image", image)
    cv2.imshow("Output Image", output_image)
    cv2.waitKey(10000)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
