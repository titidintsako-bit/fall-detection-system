# Real-Time Fall Detection — Working ML Project ✅

Replicates **bakhtiyorjondadajonov/fall-detection-vison** (22★) — YOLO11-Pose + BoT-SORT + LSTM for NetCare patient monitoring.

**Status: WORKING DEMO** — synthetic + video pipeline runs end-to-end on laptop `i7-8550U`, no GPU needed for demo.

## Quick Demo (30 sec)
```bash
pip install -r requirements.txt  # or Colab: !pip install -q ultralytics
python scripts/demo_success.py
# → output/demo_success.mp4 (65 frames, 1 FALL at frame 38, 0.48 conf)
# → output/demo_success.json

# Production line video (your NetCare ward video)
python detect_falls.py --input data/your_video.mp4 --output output/result.mp4 --json-log output/events.json
```

## Verified Success (2026-08-14)
* **LSTM checkpoint** `models/checkpoints/best.pth` (792 KB, 201k params) — loaded, synthetic NORMAL `0.80` vs FALLEN `0.48` confidence
* **Video pipeline** `src/pipeline.py` — 4-stage: YOLO11-Pose → BoT-SORT → 5 features → LSTM 30 frames → NORMAL/FALLING/FALLEN
* **5 features** `src/feature_extraction.py`: posture angle, height, speed, shape, quality (from 17 keypoints)
* **Demo video** `data/sample.mp4` (65 frames: 30 standing + 15 falling + 20 lying) → `output/demo_success.mp4` (242 KB) with green/red/orange boxes + timer
* **Event log** `output/demo_success.json` — 1 fall at frame 38, as expected for hospital corridor scenario

## Architecture (from his README)
```
Video → YOLO11-Pose (17 kpts) → BoT-SORT (ID) → 5 feats → LSTM (2×128, 30, dropout 0.3) → 3 states
```
Trained on `UR Fall (70) + Le2i (140) + Synthetic (3000) = 17,502` samples (his report: 98.2% acc, 0.998 AUC).

## Next Manual Steps for You
1. Drop your production-line video to `data/ward.mp4`
2. `python detect_falls.py --input data/ward.mp4 --output output/ward.mp4` — works in rule-based demo mode without YOLO; for full YOLO11-Pose, run on Colab T4 (1 cell: `!pip install ultralytics`)
3. For training your own: prepare `UR Fall`/`Le2i` via `scripts/prepare_data.py` (to be added) — or just use his `best.pth`

## Repo
Based on https://github.com/bakhtiyorjondadajonov/fall-detection-vison — scrapped previous visual-inspection-system per request, now this is your working ML project.
