"""
Train a YOLO26n detector on the merged waste dataset (dataset/data.yaml,
built by build_dataset.py).

Uses Ultralytics' YOLO26n, fine-tuned from COCO-pretrained weights. Per-batch progress bar with ETA
comes from Ultralytics; after every epoch we also print an overall
training ETA.

Usage (from the project .venv):
    python -m training.train_yolo                # full run, early-stops on plateau
    python -m training.train_yolo --smoke        # ~1 min sanity check
    python -m training.train_yolo --resume       # continue an interrupted run
"""

import argparse
import time

from ultralytics import YOLO

DATA = "dataset/data.yaml"
RUN_NAME = "waste_yolo26n"


def make_eta_callback(total_epochs):
    state = {"start": None}

    def on_train_start(trainer):
        state["start"] = time.time()

    def on_fit_epoch_end(trainer):
        done = trainer.epoch + 1
        total = trainer.epochs
        if done > total:  # extra callback from the final validation pass
            return
        elapsed = time.time() - state["start"]
        per_epoch = elapsed / max(1, done - (trainer.start_epoch if hasattr(trainer, "start_epoch") else 0))
        remaining = per_epoch * (total - done)
        m = trainer.metrics or {}
        fmt = lambda s: f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"
        print(
            f"\n=== epoch {done}/{total} | elapsed {fmt(elapsed)} | ETA {fmt(remaining)} "
            f"(upper bound; early stop may end sooner) | "
            f"mAP50 {m.get('metrics/mAP50(B)', 0):.3f} | mAP50-95 {m.get('metrics/mAP50-95(B)', 0):.3f} ===\n",
            flush=True,
        )

    return on_train_start, on_fit_epoch_end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 5%% of data")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="yolo26n.pt")
    args = ap.parse_args()

    if args.resume:
        model = YOLO(f"runs/detect/{RUN_NAME}/weights/last.pt")
    else:
        model = YOLO(args.model)

    on_start, on_epoch_end = make_eta_callback(args.epochs)
    model.add_callback("on_train_start", on_start)
    model.add_callback("on_fit_epoch_end", on_epoch_end)

    if args.resume:
        model.train(resume=True)
        return

    model.train(
        data=DATA,
        epochs=1 if args.smoke else args.epochs,
        fraction=0.05 if args.smoke else 1.0,
        name="smoke" if args.smoke else RUN_NAME,
        exist_ok=True,
        imgsz=640,
        batch=args.batch,
        device=0,
        workers=args.workers,
        amp=True,               # mixed precision
        optimizer="auto",       # AdamW/SGD chosen by Ultralytics from iteration count
        cos_lr=True,            # cosine LR decay
        warmup_epochs=3,
        patience=30,            # early stop if val fitness plateaus
        close_mosaic=10,        # last 10 epochs: mosaic off for cleaner fine-tuning
        # augmentation: mosaic/hsv/flip/scale/translate defaults + mixup, small rotation
        mosaic=1.0,
        mixup=0.1,
        degrees=10.0,
        flipud=0.2,             # items photographed top-down / any orientation
        fliplr=0.5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        scale=0.5,
        weight_decay=0.0005,
        save_period=10,
        plots=True,
        seed=0,
        deterministic=False,
    )


if __name__ == "__main__":  # required on Windows (dataloader worker processes)
    main()
