# Fall detection (NetCare-style)

YOLO11-Pose + BoT-SORT tracking + a 5-feature LSTM that labels each person `NORMAL` / `FALLING` / `FALLEN`. Built for ward / corridor clips (one or more people, crash-pad drills included).

This is **not** a paper reproduction. Upstream [bakhtiyorjondadajonov/fall-detection-vison](https://github.com/bakhtiyorjondadajonov/fall-detection-vison) reports 98.2% accuracy on UR Fall + Le2i + synthetic data. That figure is **theirs**; this repo does not claim it.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/titidintsako-bit/fall-detection-system/blob/master/notebooks/train_colab.ipynb)

## Quick start

```bash
pip install -r requirements.txt
python detect_falls.py --input data/ward.mp4 --output output/ward_result.mp4 --device cpu
```

Colab: `pip install -q -r requirements.txt`.

**YOLO11-Pose is required** for `detect_falls.py`. `scripts/demo_success.py` is synthetic/contour-only (white blob on `data/sample.mp4`) and does not run the pose tracker.

Default `--confidence` is **0.25**. A real ~8s ward clip (person falls onto a crash pad at ~2.2s) was missed at 0.40 (overlay stayed `NORMAL` 0.26) and caught at 0.25 (fall at 2.20s, conf 0.39).

## Architecture

```
Video → YOLO11-Pose (17 COCO kpts) → BoT-SORT (ID)
      → 5 features (posture, height, speed, shape, quality)
      → LSTM (input 5, hidden 128, 2 layers, dropout 0.3, LayerNorm, 3 classes)
      → annotated video + one JSON log
```

Checkpoint: `models/checkpoints/best.pth`. Load uses `torch.load(..., weights_only=False)`. Missing or unreadable checkpoints **abort** — inference never silently uses random weights.

Train (synthetic 5-D windows that match what the LSTM sees; YOLO stays pretrained):

```bash
python scripts/train_lstm.py --epochs 25 --device auto --out models/checkpoints/best.pth
```

Colab notebook: [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) (free T4, typically <10 min). Real videos still need YOLO-Pose at inference.

## JSON log

One results file: same name as `--output` with a `.json` extension (`output/ward_result.json`). Override with `--json-log` if you need a different path. It writes:

```json
{
  "events": [
    {
      "type": "fall",
      "track_id": 1,
      "start_frame": 55,
      "timestamp_start": "2.20s",
      "confidence": 0.39,
      "probs": {"NORMAL": 0.22, "FALLING": 0.39, "FALLEN": 0.39}
    }
  ],
  "frames": [
    {
      "frame": 55,
      "timestamp": "2.20s",
      "tracks": [
        {
          "id": 1,
          "state": "FALLING",
          "conf": 0.39,
          "probs": {"NORMAL": 0.22, "FALLING": 0.39, "FALLEN": 0.39},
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
    "max_fallen_prob": 0.39,
    "first_fall_timestamp": "2.20s",
    "confidence_threshold": 0.25
  }
}
```

## Public fall detection datasets

These are freely available video datasets for testing and validation:

| Dataset | Description | Link |
|---|---|---|
| **UR Fall Detection (URFD)** | 70 clips (30 falls, 40 ADLs). Multi-view RGB + depth from Kinect. Lab setting with actors performing falls. | [URFD page](http://wwwhomes.uni-bielefeld.de/birkemey/URFD) |
| **Le2i Fall Detection** | 200+ clips across 4 rooms (living room, kitchen, bedroom, office). Ceiling-mounted surveillance cameras. Closest to elderly care deployment. | [Le2i page](https://le2i.cnrs.fr/Fall-Detection-in-Home/) (request access) |
| **UP-Fall Detection** | 11 subjects, 17 activities. Multi-sensor + video. | [UP-Fall page](https://sites.google.com/a/up.edu.mx/hoscvf-dataset/) |
| **MW-Fall** | Multi-view falls in a room. RGB + depth. | Search "MW-Fall dataset" |

**Recommended for your use case:** The Le2i dataset is the best match -- ceiling-mounted surveillance in home/care environments, which is closest to hospital/elderly care deployment.

### How to test with these datasets

1. Download a dataset (URFD is the easiest to get)
2. Place video files in  (e.g., )
3. Run inference:
   
4. Check the JSON log for detected events

## Public fall detection datasets

| Dataset | Description | Link |
|---|---|---|
| **UR Fall Detection (URFD)** | 70 clips (30 falls, 40 ADLs). Multi-view RGB + depth. | [URFD](http://wwwhomes.uni-bielefeld.de/birkemey/URFD) |
| **Le2i Fall Detection** | 200+ clips, 4 rooms. Ceiling-mounted surveillance cameras. Closest to elderly care. | [Le2i](https://le2i.cnrs.fr/Fall-Detection-in-Home/) (request access) |
| **UP-Fall Detection** | 11 subjects, 17 activities. Multi-sensor + video. | [UP-Fall](https://sites.google.com/a/up.edu.mx/hoscvf-dataset/) |

**Recommended:** Le2i dataset -- surveillance in care environments.

## Tests

```bash
python -m pytest tests -q
# or
python tests/test_fall_detector.py
```

No YOLO import. Needs `torch`.
