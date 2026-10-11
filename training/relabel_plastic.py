"""
Re-sort the Trash Detection dataset's generic PLASTIC class into our finer
plastic classes, using zero-shot CLIP on each box crop.

Writes dataset_sources/plastic_relabel.json, consumed by build_dataset.py:
    {"<image stem>": {"<line index>": "<our class name>" | null, ...}, ...}
null = box was filtered out (bad box, cluttered image, or CLIP says it's not
one of our plastic classes). Also writes per-class contact sheets to
dataset_sources/relabel_review/ for spot-checking.
"""

import json
import os
import random
import re
from collections import Counter, defaultdict

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

random.seed(0)

SRC_DIR = os.path.join("dataset_sources", "trash_detection_raw")
OUT_JSON = os.path.join("dataset_sources", "plastic_relabel.json")
REVIEW_DIR = os.path.join("dataset_sources", "relabel_review")
PLASTIC_ID = 5

MAX_BOXES_PER_IMAGE = 10   # more than this = pile / clutter, boxes unreliable
MIN_SIDE = 0.12            # normalized; thinner/smaller boxes are slivers or parts (caps, labels)
MIN_MAX_SIDE = 0.30        # whole objects are big; small boxes are mostly parts
MAX_ASPECT = 5.0
MIN_CONFIDENCE = 0.6

# our class -> text prompts. "other" prompts soak up things that aren't ours.
PROMPTS = {
    "plastic_bottle": [
        "a photo of a plastic bottle",
        "a photo of a plastic water bottle",
        "a photo of a crushed plastic bottle",
        "a photo of a plastic milk jug",
        "a photo of a large plastic juice bottle",
        "a photo of a plastic shampoo bottle",
    ],
    "plastic_bag": [
        "a photo of a plastic bag",
        "a photo of a crumpled plastic shopping bag",
    ],
    "plastic_container": [
        "a photo of a clear plastic food container",
        "a photo of a plastic clamshell takeout box",
        "a photo of a plastic tub",
        "a photo of a plastic cup",
        "a photo of a yogurt cup",
    ],
    "other": [
        "a photo of a plastic lid",
        "a photo of a plastic plate",
        "a photo of a zip lock bag",
        "a photo of a glass jar",
        "a photo of a metal can",
        "a photo of food",
        "a photo of a bottle cap",
        "a photo of a piece of paper",
        "a photo of a glass bottle",
        "a photo of a blurry background",
        "a photo of a small piece of an object",
    ],
}


def polygon_to_bbox(values):
    xs, ys = values[0::2], values[1::2]
    return min(xs), min(ys), max(xs), max(ys)  # x0, y0, x1, y1


def load_plastic_boxes():
    """-> {stem: [(line_idx, x0, y0, x1, y1), ...]} for PLASTIC lines only."""
    out = {}
    for fname in os.listdir(SRC_DIR):
        if not fname.endswith(".txt"):
            continue
        stem = fname[:-4]
        if not os.path.exists(os.path.join(SRC_DIR, stem + ".jpg")):
            continue
        boxes = []
        with open(os.path.join(SRC_DIR, fname)) as f:
            for i, line in enumerate(f):
                parts = line.split()
                if not parts or int(parts[0]) != PLASTIC_ID:
                    continue
                values = [float(v) for v in parts[1:]]
                if len(values) == 4:
                    cx, cy, w, h = values
                    box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                else:
                    box = polygon_to_bbox(values)
                boxes.append((i,) + box)
        if boxes:
            out[stem] = boxes
    return out


def box_ok(x0, y0, x1, y1):
    w, h = x1 - x0, y1 - y0
    if min(w, h) < MIN_SIDE or max(w, h) < MIN_MAX_SIDE:
        return False
    return max(w, h) / min(w, h) <= MAX_ASPECT


def main():
    boxes_by_stem = load_plastic_boxes()
    n_total = sum(len(b) for b in boxes_by_stem.values())
    print(f"{len(boxes_by_stem)} images / {n_total} PLASTIC boxes")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    labels, prompt_class = [], []
    for cls, texts in PROMPTS.items():
        for t in texts:
            labels.append(t)
            prompt_class.append(cls)
    with torch.no_grad():
        t_in = processor(text=labels, return_tensors="pt", padding=True).to(device)
        t_emb = model.get_text_features(**t_in)
        t_emb = t_emb if torch.is_tensor(t_emb) else t_emb.pooler_output
        t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True)
    classes = list(PROMPTS)
    class_idx = torch.tensor([classes.index(c) for c in prompt_class], device=device)

    result = defaultdict(dict)
    reasons = Counter()
    crops = []  # (stem, line_idx, PIL crop, box)
    for stem, boxes in boxes_by_stem.items():
        if len(boxes) > MAX_BOXES_PER_IMAGE:
            for i, *_ in boxes:
                result[stem][str(i)] = None
                reasons["cluttered image"] += 1
            continue
        img = Image.open(os.path.join(SRC_DIR, stem + ".jpg")).convert("RGB")
        W, H = img.size
        for i, x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = (max(0, x0), max(0, y0), min(1, x1), min(1, y1))
            if not box_ok(x0, y0, x1, y1):
                result[stem][str(i)] = None
                reasons["bad box"] += 1
                continue
            crops.append((stem, i, img.crop((x0 * W, y0 * H, x1 * W, y1 * H)), (x0, y0, x1, y1)))

    print(f"classifying {len(crops)} crops ({sum(reasons.values())} filtered before CLIP)")
    kept = defaultdict(list)
    BATCH = 64
    for s in range(0, len(crops), BATCH):
        batch = crops[s:s + BATCH]
        with torch.no_grad():
            inp = processor(images=[c[2] for c in batch], return_tensors="pt").to(device)
            emb = model.get_image_features(**inp)
            emb = emb if torch.is_tensor(emb) else emb.pooler_output
            emb = emb / emb.norm(dim=-1, keepdim=True)
            probs = (100 * emb @ t_emb.T).softmax(dim=-1)
            # sum prompt probabilities within each class
            cls_probs = torch.zeros(len(batch), len(classes), device=device).index_add_(1, class_idx, probs)
        for (stem, i, crop, box), p in zip(batch, cls_probs):
            conf, k = p.max(dim=0)
            name = classes[int(k)]
            if name == "other" or conf < MIN_CONFIDENCE:
                result[stem][str(i)] = None
                reasons["other/low confidence"] += 1
            else:
                result[stem][str(i)] = name
                kept[name].append((stem, box, float(conf)))
        print(f"  {min(s + BATCH, len(crops))}/{len(crops)}", end="\r")
    print()

    with open(OUT_JSON, "w") as f:
        json.dump(result, f)

    print("Filtered:", dict(reasons))
    print("Relabeled PLASTIC boxes:")
    for name in PROMPTS:
        if name != "other":
            print(f"  {name}: {len(kept[name])}")

    os.makedirs(REVIEW_DIR, exist_ok=True)
    T = 224
    for name, items in kept.items():
        sel = random.sample(items, min(48, len(items)))
        sheet = Image.new("RGB", (T * 8, T * ((len(sel) + 7) // 8)))
        for n, (stem, (x0, y0, x1, y1), conf) in enumerate(sel):
            img = Image.open(os.path.join(SRC_DIR, stem + ".jpg")).convert("RGB")
            W, H = img.size
            ImageDraw.Draw(img).rectangle([x0 * W, y0 * H, x1 * W, y1 * H], outline="red", width=5)
            sheet.paste(img.resize((T, T)), ((n % 8) * T, (n // 8) * T))
        sheet.save(os.path.join(REVIEW_DIR, f"{name}.jpg"))
    print(f"Contact sheets in {REVIEW_DIR}/")


if __name__ == "__main__":
    main()
