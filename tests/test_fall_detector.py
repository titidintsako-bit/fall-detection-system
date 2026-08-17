"""Lightweight tests — no ultralytics / YOLO.

Run:
  python -m pytest tests -q
  python tests/test_fall_detector.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise SystemExit(f"torch is required for tests: {e}") from e

from feature_extraction import extract_features
from models.fall_detector import FallDetector
from track_manager import TrackManager


class DummyLSTM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(5, 3)

    @torch.no_grad()
    def predict(self, x):
        logits = torch.zeros(x.shape[0], 3)
        logits[:, 2] = 5.0
        return torch.softmax(logits, dim=-1)


def _kpts_from_bbox(x1, y1, x2, y2):
    kpts = np.zeros((17, 2), dtype=np.float32)
    cx = (x1 + x2) / 2.0
    kpts[0] = [cx, y1]
    kpts[11] = [cx - 4, y1 + 0.6 * (y2 - y1)]
    kpts[12] = [cx + 4, y1 + 0.6 * (y2 - y1)]
    return kpts


class TestFallDetector(unittest.TestCase):
    def test_forward_shape(self):
        m = FallDetector()
        x = torch.zeros(1, 30, 5)
        y = m(x)
        self.assertEqual(tuple(y.shape), (1, 3))

    def test_extract_features_5vector(self):
        kpts = _kpts_from_bbox(10, 20, 40, 120)
        conf = np.ones(17, dtype=np.float32) * 0.9
        bbox = np.array([10, 20, 40, 120], dtype=np.float32)
        feats, cy = extract_features(kpts, conf, bbox, prev_center_y=None, img_h=200)
        self.assertEqual(feats.shape, (5,))
        self.assertEqual(feats.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(feats)))
        self.assertGreater(cy, 0)

    def test_warmup_emits_new_fall(self):
        tm = TrackManager(1, DummyLSTM(), conf_thresh=0.25)
        stand = {
            "kpts": _kpts_from_bbox(10, 10, 30, 90),
            "conf": np.ones(17, dtype=np.float32) * 0.9,
            "bbox": np.array([10, 10, 30, 90], dtype=np.float32),
        }
        state, conf, feats, probs = tm.update(stand, img_h=100, frame_idx=0)
        self.assertEqual(state, "NORMAL")
        self.assertFalse(tm.is_new_fall())

        fallen = {
            "kpts": _kpts_from_bbox(0, 80, 40, 95),
            "conf": np.ones(17, dtype=np.float32) * 0.9,
            "bbox": np.array([0, 80, 40, 95], dtype=np.float32),
        }
        state, conf, feats, probs = tm.update(fallen, img_h=100, frame_idx=5)
        self.assertEqual(state, "FALLEN")
        self.assertIn("NORMAL", probs)
        self.assertIn("FALLING", probs)
        self.assertIn("FALLEN", probs)
        self.assertTrue(tm.is_new_fall())
        self.assertEqual(tm.fallen_since, 5)
        self.assertAlmostEqual(tm.fallen_duration(15, 10), 1.0)

    def test_checkpoint_roundtrip_weights_only_false(self):
        m = FallDetector()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01)
        x = torch.randn(1, 30, 5)
        with torch.no_grad():
            before = m(x).clone()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "best.pth"
            torch.save({"state_dict": m.state_dict(), "val_acc": 0.0, "epoch": 1,
                        "label_names": ["NORMAL", "FALLING", "FALLEN"]}, path)
            blob = torch.load(path, map_location="cpu", weights_only=False)
        m2 = FallDetector()
        m2.load_state_dict(blob["state_dict"])
        m2.eval()
        with torch.no_grad():
            after = m2(x)
        self.assertTrue(torch.allclose(before, after, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
