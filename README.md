# Fall Detection ML Project

YOLO11-Pose + BoT-SORT tracking + a 5-feature LSTM that labels each person `NORMAL` / `FALLING` / `FALLEN`. Built for ward/corridor clips (one or more people, crash-pad drills included).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/titidintsako-bit/fall-detection-ml-project/blob/master/notebooks/train_colab.ipynb)

> **Note:** This is **not** a paper reproduction. Upstream [bakhtiyorjondadajonov/fall-detection-vison](https://github.com/bakhtiyorjondadajonov/fall-detection-vison) reports 98.2% accuracy on UR Fall + Le2i + synthetic data. That figure is **theirs**; this repo does not claim it.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run inference on a sample video
python detect_falls.py --input data/ward.mp4 --output output/ward_result.mp4 --device cpu
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--input` | *(required)* | Input video file |
| `--output` | — | Output annotated video (mp4) |
| `--json-log` | Next to `--output`, same stem, `.json` | Results JSON path |
| `--confidence` | `0.25` | Fall detection confidence threshold |
| `--device` | `auto` | `auto` \| `cuda` \| `cpu` |
| `--model` | `models/checkpoints/best.pth` | LSTM checkpoint (`.pth` or `.onnx`) |
| `--yolo-model` | `yolo11n-pose.pt` | YOLO pose weights |
| `--onnx` | — | Path to ONNX model (overrides `--model`) |

**Default confidence is 0.25.** A real ~8s ward clip (person falls onto a crash pad at ~2.2s) was missed at 0.40 (overlay stayed `NORMAL` at 0.26) and caught at 0.25 (fall at 2.20s, conf 0.39).

---

## Architecture

```
Video → YOLO11-Pose (17 COCO keypoints) → BoT-SORT (ID tracking)
      → 5 biomechanical features (posture, height, speed, shape, quality)
      → Sliding window (30 frames)
      → LSTM classifier (input 5, hidden 128, 2 layers, dropout 0.3, LayerNorm)
      → State latching (anti-flicker)
      → Annotated video + JSON event log
```

### 5 Biomechanical Features

Extracted from 17 COCO keypoints per frame:

| # | Feature | Description |
|---|---|---|
| 0 | `body_angle` | Hip→nose angle vs vertical (0 = upright, 0.5 = horizontal) |
| 1 | `cog_height` | Center of gravity y / frame height (0 = top, 1 = bottom) |
| 2 | `vertical_velocity` | Signed delta of `cog_height` (+ = moving down) |
| 3 | `bbox_aspect_ratio` | Bounding box width/height, clamped to [0, 5] |
| 4 | `keypoint_confidence` | Mean of 17 keypoint confidences |

### State Latching

The `TrackManager` implements **state latching** to prevent fall detection flickering:

- **Lock:** After **3 consecutive** frames classified as `FALLING` or `FALLEN`, the state locks to `FALLEN`
- **Recovery:** Requires **20 consecutive** `NORMAL` predictions (~0.8s at 25 fps) to unlock
- **Warmup:** Latching does not engage during the first 30 frames (sliding window fill)

This prevents brief model fluctuations from triggering false alarms while maintaining sensitivity to genuine falls.

```python
# Tunable constants in src/track_manager.py
MIN_CONFIRM_FRAMES = 3   # consecutive fall-classified frames to lock
RECOVERY_FRAMES = 20     # consecutive NORMAL frames to unlock
```

---

## Training

Train the LSTM on synthetic 5-feature windows (YOLO stays pretrained):

```bash
python scripts/train_lstm.py --epochs 25 --device auto --out models/checkpoints/best.pth
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--epochs` | `25` | Training epochs |
| `--batch` | `64` | Batch size |
| `--n-per-class` | `4000` | Synthetic samples per class |
| `--seed` | `42` | Random seed |
| `--features-npz` | — | Optional NPZ with real features (`X` shape `(N,30,5)`, `y`) |
| `--export-onnx` | — | Export trained model to ONNX |

### Colab Training

Use the free T4 GPU in Google Colab (~10 minutes):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/titidintsako-bit/fall-detection-ml-project/blob/master/notebooks/train_colab.ipynb)

Real videos still need YOLO-Pose at inference (not included in Colab training).

---

## JSON Output

One results file: same name as `--output` with a `.json` extension. Override with `--json-log`.

```json
{
  "events": [
    {
      "type": "fall",
      "track_id": 1,
      "start_frame": 91,
      "timestamp_start": "3.64s",
      "confidence": 0.80,
      "probs": {"NORMAL": 0.20, "FALLING": 0.80, "FALLEN": 0.00}
    }
  ],
  "frames": [
    {
      "frame": 91,
      "timestamp": "3.64s",
      "tracks": [
        {
          "id": 1,
          "state": "FALLING",
          "conf": 0.80,
          "probs": {"NORMAL": 0.20, "FALLING": 0.80, "FALLEN": 0.00},
          "bbox": [120.0, 80.0, 420.0, 360.0]
        }
      ]
    }
  ],
  "summary": {
    "total_falls": 1,
    "persons_tracked": 1,
    "frames": 203,
    "fps": 25.0,
    "max_fallen_prob": 0.80,
    "first_fall_timestamp": "3.64s",
    "confidence_threshold": 0.25
  }
}
```

---

## Testing with Public Datasets

| Dataset | Description | Size | Link |
|---|---|---|---|
| **UR Fall Detection (URFD)** | Multi-view RGB + depth from Kinect. Lab setting with actors. | 70 clips (30 falls, 40 ADLs) | [Download](http://wwwhomes.uni-bielefeld.de/birkemey/URFD) |
| **Le2i Fall Detection** | Ceiling-mounted surveillance in home environments. Closest to elderly care. | 200+ clips, 4 rooms | [Request access](https://le2i.cnrs.fr/Fall-Detection-in-Home/) |
| **UP-Fall Detection** | Multi-sensor + video. 11 subjects, 17 activities. | 11 subjects | [Download](https://sites.google.com/a/up.edu.mx/hoscvf-dataset/) |
| **MW-Fall** | Multi-view falls in a room. RGB + depth. | Multi-view | Search "MW-Fall dataset" |

**Recommended:** Le2i dataset — ceiling-mounted surveillance in care environments, closest to hospital/elderly care deployment.

### How to Test

```bash
# 1. Download a dataset (URFD is easiest to get)
#    Place video files in data/ (e.g., data/ur_fall_clip01.avi)

# 2. Run inference
python detect_falls.py --input data/ur_fall_clip01.avi --output output/ur_fall_result.mp4 --device cpu

# 3. Check the JSON log
cat output/ur_fall_result.json
```

---

## Project Structure

```
fall-detection-ml-project/
├── detect_falls.py          # CLI entry point
├── src/
│   ├── detector.py          # YOLO11-Pose + BoT-SORT wrapper
│   ├── feature_extraction.py # 5 biomechanical features
│   ├── track_manager.py     # Per-person sliding window + LSTM + state latching
│   ├── onnx_wrapper.py      # ONNX Runtime drop-in
│   └── pipeline.py          # End-to-end pipeline
├── models/
│   ├── fall_detector.py     # LSTM model definition
│   └── checkpoints/         # best.pth + best.onnx
├── scripts/
│   ├── train_lstm.py        # Training script
│   └── demo_success.py      # Contour-based demo (no YOLO)
├── notebooks/
│   └── train_colab.ipynb    # Colab training notebook
├── tests/
│   └── test_fall_detector.py # Unit tests (12 tests)
├── configs/
│   └── botsort.yaml         # BoT-SORT tracker config
├── data/                    # Sample videos
└── output/                  # Inference results
```

---

## Tests

```bash
python -m pytest tests -v
```

12 tests covering:
- Model forward pass shape
- Feature extraction (5-vector output, finite values)
- Checkpoint save/load roundtrip
- ONNX export and parity with PyTorch
- TrackManager edge cases (zero detections, confidence thresholding)
- State latching (flicker prevention, recovery, warmup behavior)

No YOLO import required — tests use synthetic data and a `DummyLSTM`.

---

## Checkpoint Safety

Missing or unreadable checkpoints **abort** — inference never silently uses random weights:

```
LSTM checkpoint not found: models/checkpoints/best.pth
Train one with: python scripts/train_lstm.py --out models/checkpoints/best.pth
```
