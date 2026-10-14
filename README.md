# Oscar

Waste-item detection for a fixed camera over a cardboard backdrop. Run everything from the project root.

## Layout

| Folder | Contents |
|---|---|
| `pipelines/` | End-to-end pipelines: `salient_pipeline` (isnet salient-object mask, no trained detector) and `integrated_detection` (YOLO → SAM, backdrop fallback) |
| `segmentation/` | `salient`, `sam_segment`, `grabcut`, `canny` |
| `detection/` | `yolo_pretrained_test` (YOLO inference helper) |
| `analysis/` | `object_analysis`: mask cleanup, size and color measurement, backdrop detection, run recording |
| `training/` | `relabel_plastic`, `build_dataset`, `train_yolo` |

## Running

```
python -m pipelines.salient_pipeline
python -m pipelines.integrated_detection
python -m training.train_yolo
```

Each pipeline run is saved to `output/<pipeline>/history/<timestamp>/` (images + `meta.json`) and mirrored to `output/<pipeline>/`.
Real-world size needs `PIXELS_PER_INCH` set in `analysis/object_analysis.py`.
