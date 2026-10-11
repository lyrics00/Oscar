"""
Merge downloaded source datasets (dataset_sources/) into one YOLO-format
training set under dataset/, remapped onto our 8-class waste-sorting
taxonomy: food_waste, plastic_bottle, plastic_bag, chip_bag,
plastic_plate, plastic_container, cardboard, reject.

Sources used:
- Trash Detection Dataset (Mendeley, z732f9pwxt): BIODEGRADABLE, CARDBOARD,
  GLASS, METAL, PAPER, PLASTIC - labels are YOLO polygon segmentation
  (class + many x,y points), converted to bounding boxes here (min/max of
  the polygon). BIODEGRADABLE->food_waste, CARDBOARD->cardboard. PLASTIC is
  generic (bottles, jugs, bags, clamshells, tubs...), so run
  training.relabel_plastic first: it sorts each PLASTIC box into plastic_bottle /
  plastic_bag / plastic_container with zero-shot CLIP and drops cluttered
  images, tiny/sliver boxes and low-confidence crops (~15% noise remains).
  GLASS/METAL/PAPER dropped, not in our taxonomy.
- PlasticVision-BD (Mendeley, wsxmhf8sgv): Plastic-Bottle, Plastic-Cup,
  Plastic-Packet, Plastic-Straw, Polythene - native YOLO bounding boxes.
  Plastic-Bottle->plastic_bottle, Plastic-Packet->chip_bag (closest proxy
  for flexible snack packaging), Polythene->plastic_bag, Plastic-Cup->
  plastic_container. Plastic-Straw dropped, not in our taxonomy.

Known gap: plastic_plate has ZERO coverage from either source - this
script will print a warning rather than silently ship an empty class.
`reject` is intentionally not trained as a visual class at all (it isn't
a coherent visual category - "whatever doesn't match the other 7"); it's
meant to be handled at inference time as a confidence-threshold fallback,
not sourced here.

Images are pooled from all of each source's original splits and re-split
85/15 into our own train/val, grouped by source photo (the Roboflow exports
contain up to 3 augmented copies of each photo, which must not straddle the
train/val boundary).
"""

import json
import os
import random
import re
import shutil
from collections import Counter

random.seed(0)

SOURCES_DIR = "dataset_sources"
OUT_DIR = "dataset"
VAL_FRACTION = 0.15

CLASSES = [
    "food_waste", "plastic_bottle", "plastic_bag", "chip_bag",
    "plastic_plate", "plastic_container", "cardboard", "reject",
]
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}


def polygon_to_bbox(values):
    """values: [x1,y1,x2,y2,...] normalized -> (cx, cy, w, h) normalized."""
    xs = values[0::2]
    ys = values[1::2]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return (x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min


def convert_trash_detection():
    src_dir = os.path.join(SOURCES_DIR, "trash_detection_raw")
    local_names = ["BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC"]
    remap = {"BIODEGRADABLE": "food_waste", "CARDBOARD": "cardboard"}

    # PLASTIC is generic in this source; relabel_plastic.py sorts each box into
    # bottle/bag/container with CLIP and filters bad boxes (null = drop).
    with open(os.path.join(SOURCES_DIR, "plastic_relabel.json")) as f:
        plastic_relabel = json.load(f)

    samples = []
    for fname in os.listdir(src_dir):
        if not fname.endswith(".txt"):
            continue
        img_path = os.path.join(src_dir, fname[:-4] + ".jpg")
        if not os.path.exists(img_path):
            continue

        out_lines = []
        with open(os.path.join(src_dir, fname)) as f:
            for line_idx, line in enumerate(f):
                parts = line.split()
                if not parts:
                    continue
                local_name = local_names[int(parts[0])]
                if local_name == "PLASTIC":
                    mapped = plastic_relabel.get(fname[:-4], {}).get(str(line_idx))
                    if mapped is None:
                        continue
                elif local_name in remap:
                    mapped = remap[local_name]
                else:
                    continue
                values = [float(v) for v in parts[1:]]
                cx, cy, w, h = values if len(values) == 4 else polygon_to_bbox(values)
                class_id = CLASS_INDEX[mapped]
                out_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        if out_lines:
            samples.append((img_path, out_lines))
    return samples


def convert_plasticvision():
    base = os.path.join(SOURCES_DIR, "plasticvision_raw", "plastic waste")
    local_names = ["Plastic-Bottle", "Plastic-Cup", "Plastic-Packet", "Plastic-Straw", "Polythene"]
    remap = {
        "Plastic-Bottle": "plastic_bottle",
        "Plastic-Cup": "plastic_container",
        "Plastic-Packet": "chip_bag",
        "Polythene": "plastic_bag",
    }

    samples = []
    for split in ("train", "valid", "test"):
        labels_dir = os.path.join(base, split, "labels")
        images_dir = os.path.join(base, split, "images")
        if not os.path.isdir(labels_dir):
            continue
        for fname in os.listdir(labels_dir):
            if not fname.endswith(".txt"):
                continue
            img_path = os.path.join(images_dir, fname[:-4] + ".jpg")
            if not os.path.exists(img_path):
                continue

            out_lines = []
            with open(os.path.join(labels_dir, fname)) as f:
                for line in f:
                    parts = line.split()
                    if not parts:
                        continue
                    local_name = local_names[int(parts[0])]
                    if local_name not in remap:
                        continue
                    cx, cy, w, h = (float(v) for v in parts[1:5])
                    class_id = CLASS_INDEX[remap[local_name]]
                    out_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            if out_lines:
                samples.append((img_path, out_lines))
    return samples


def source_photo_key(img_path):
    """Roboflow exports name augmented copies '<photo>_jpg.rf.<hash>.jpg'; all
    copies of one photo share the '<photo>' prefix."""
    name = os.path.basename(img_path)
    m = re.match(r"(.+?)_(?:jpg|jpeg|png)\.rf\.", name, re.I)
    return m.group(1) if m else name


def split_by_photo(samples):
    """Split so every augmented copy of a photo lands on the same side -
    a random per-image split leaks near-duplicates into val and inflates
    its metrics."""
    groups = {}
    for s in samples:
        groups.setdefault(source_photo_key(s[0]), []).append(s)
    keys = sorted(groups)
    random.shuffle(keys)
    n_val_target = int(len(samples) * VAL_FRACTION)
    val_samples, train_samples = [], []
    for k in keys:
        (val_samples if len(val_samples) < n_val_target else train_samples).extend(groups[k])
    return train_samples, val_samples


def write_dataset(samples):
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT_DIR, "labels", split), exist_ok=True)

    train_samples, val_samples = split_by_photo(samples)
    random.shuffle(train_samples)

    for split, split_samples in (("train", train_samples), ("val", val_samples)):
        for i, (img_path, lines) in enumerate(split_samples):
            ext = os.path.splitext(img_path)[1]
            out_img = os.path.join(OUT_DIR, "images", split, f"img_{i:05d}{ext}")
            out_lbl = os.path.join(OUT_DIR, "labels", split, f"img_{i:05d}.txt")
            shutil.copy(img_path, out_img)
            with open(out_lbl, "w") as f:
                f.write("\n".join(lines) + "\n")

    return len(train_samples), len(val_samples)


def write_data_yaml():
    with open(os.path.join(OUT_DIR, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(OUT_DIR)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(CLASSES)}\n")
        f.write(f"names: {CLASSES}\n")


def main():
    samples = convert_trash_detection() + convert_plasticvision()

    class_counts = Counter()
    for _, lines in samples:
        for line in lines:
            class_counts[int(line.split()[0])] += 1

    print("Instance counts per class:")
    for i, name in enumerate(CLASSES):
        print(f"  {name}: {class_counts.get(i, 0)}")
    if class_counts.get(CLASS_INDEX["plastic_plate"], 0) == 0:
        print("  NOTE: plastic_plate has ZERO instances - no source dataset covered it. "
              "You'll need to supplement this class separately before training.")
    print("  NOTE: 'reject' is intentionally not trained as a visual class - "
          "handle it at inference as a confidence-threshold fallback instead.")

    n_train, n_val = write_dataset(samples)
    write_data_yaml()
    print(f"\nWrote {n_train} train / {n_val} val images to {OUT_DIR}/")


if __name__ == "__main__":
    main()
