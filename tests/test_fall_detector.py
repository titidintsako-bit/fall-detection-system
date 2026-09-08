"""Lightweight tests â€” no ultralytics / YOLO.

Run:
  python -m pytest tests -q
  python tests/test_fall_detector.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise SystemExit(f"torch is required for tests: {e}") from e

from src.feature_extraction import extract_features
from models.fall_detector import FallDetector
from src.track_manager import TrackManager


class DummyLSTM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(5, 4)

    def forward(self, x):
        # Always predict FALLEN (class 3) with high confidence
        logits = torch.zeros(x.shape[0], 4)
        logits[:, 3] = 5.0
        return logits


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
        self.assertEqual(tuple(y.shape), (1, 4))

    def test_extract_features_5vector(self):
        kpts = _kpts_from_bbox(10, 20, 40, 120)
        conf = np.ones(17, dtype=np.float32) * 0.9
        bbox = np.array([10, 20, 40, 120], dtype=np.float32)
        feats, cog_h = extract_features(kpts, conf, bbox, prev_cog_height=None, img_h=200)
        self.assertEqual(feats.shape, (5,))
        self.assertEqual(feats.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(feats)))
        self.assertGreater(cog_h, 0)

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
        self.assertIn("SITTING", probs)
        self.assertIn("FALLING", probs)
        self.assertIn("FALLEN", probs)
        self.assertTrue(tm.is_new_fall())
        self.assertEqual(tm.fallen_since, 5)
        self.assertAlmostEqual(tm.fallen_duration(15, 10), 1.0)

    def test_checkpoint_roundtrip_weights_only_false(self):
        m = FallDetector()
        m.eval()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01)
        x = torch.randn(1, 30, 5)
        with torch.no_grad():
            before = m(x).clone()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "best.pth"
            torch.save({"state_dict": m.state_dict(), "val_acc": 0.0, "epoch": 1,
                        "label_names": ["NORMAL", "SITTING", "FALLING", "FALLEN"]}, path)
            blob = torch.load(path, map_location="cpu", weights_only=False)
        m2 = FallDetector()
        m2.load_state_dict(blob["state_dict"])
        m2.eval()
        with torch.no_grad():
            after = m2(x)
        self.assertTrue(torch.allclose(before, after, atol=1e-5))


class TestOnnxExport(unittest.TestCase):
    """ONNX export + inference parity tests."""

    def test_onnx_export_and_parity(self):
        """Export a small model to ONNX and verify outputs match PyTorch."""
        try:
            import onnxruntime
        except ImportError:
            self.skipTest("onnxruntime not installed")

        m = FallDetector()
        m.eval()
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01)

        x = torch.randn(1, 30, 5)
        with torch.no_grad():
            pt_logits = m(x)
            pt_probs = torch.softmax(pt_logits, dim=-1)

        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "test.onnx"
            torch.onnx.export(
                m, x, str(onnx_path),
                input_names=["input"], output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=17, dynamo=False,
            )
            self.assertTrue(onnx_path.is_file())

            from src.onnx_wrapper import OnnxFallDetector
            onnx_m = OnnxFallDetector(onnx_path)
            onnx_probs = onnx_m.predict(x)

        self.assertEqual(tuple(onnx_probs.shape), (1, 4))
        self.assertTrue(
            torch.allclose(pt_probs, onnx_probs, atol=1e-5),
            f"max diff: {(pt_probs - onnx_probs).abs().max().item():.6f}"
        )

    def test_onnx_predict_returns_tensor(self):
        try:
            import onnxruntime
        except ImportError:
            self.skipTest("onnxruntime not installed")

        m = FallDetector()
        m.eval()
        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "test.onnx"
            torch.onnx.export(
                m, torch.randn(1, 30, 5), str(onnx_path),
                input_names=["input"], output_names=["logits"],
                opset_version=17, dynamo=False,
            )
            from src.onnx_wrapper import OnnxFallDetector
            onnx_m = OnnxFallDetector(onnx_path)
            result = onnx_m.predict(torch.randn(1, 30, 5))
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(tuple(result.shape), (1, 4))
        # Check probabilities sum to ~1
        self.assertTrue(torch.allclose(result.sum(dim=-1), torch.ones(1), atol=1e-5))


class TestTrackManagerEdgeCases(unittest.TestCase):
    """Edge cases for TrackManager."""

    def test_zero_detections_no_crash(self):
        """TrackManager should handle missing keypoints gracefully."""
        tm = TrackManager(1, DummyLSTM(), conf_thresh=0.25)
        det = {
            "kpts": np.zeros((17, 2), dtype=np.float32),
            "conf": np.zeros(17, dtype=np.float32),
            "bbox": np.array([0, 0, 1, 1], dtype=np.float32),
        }
        state, conf, feats, probs = tm.update(det, img_h=480, frame_idx=0)
        self.assertIn(state, ["NORMAL", "SITTING", "FALLING", "FALLEN"])
        self.assertEqual(feats.shape, (5,))
        self.assertTrue(all(k in probs for k in ["NORMAL", "SITTING", "FALLING", "FALLEN"]))

    def test_track_id_preserves_state(self):
        """State should persist across multiple updates for the same track."""
        tm = TrackManager(1, DummyLSTM(), conf_thresh=0.25)
        det = {
            "kpts": _kpts_from_bbox(10, 10, 30, 90),
            "conf": np.ones(17, dtype=np.float32) * 0.9,
            "bbox": np.array([10, 10, 30, 90], dtype=np.float32),
        }
        for i in range(5):
            state, conf, _, _ = tm.update(det, img_h=100, frame_idx=i)
        self.assertEqual(state, "NORMAL")
        self.assertEqual(len(tm.buf), 5)

    def test_confidence_below_thresh_demotes_to_normal(self):
        """A FALLING prediction below conf_thresh should become NORMAL."""
        class LowConfLSTM(torch.nn.Module):
            """Returns logits where FALLING barely wins but below conf_thresh."""
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(5, 4)
            def forward(self, x):
                # logits: NORMAL=0, SITTING=1, FALLING=2, FALLEN=3
                # FALLING=0.2 -> softmax ~0.29 which is < conf_thresh=0.5
                logits = torch.zeros(x.shape[0], 4)
                logits[:, 2] = 0.2  # FALLING
                return logits

        tm = TrackManager(1, LowConfLSTM(), conf_thresh=0.5)
        det = {
            "kpts": _kpts_from_bbox(10, 10, 30, 90),
            "conf": np.ones(17, dtype=np.float32) * 0.9,
            "bbox": np.array([10, 10, 30, 90], dtype=np.float32),
        }
        # Fill buffer to 30 frames
        for i in range(30):
            state, conf, _, _ = tm.update(det, img_h=100, frame_idx=i)
        self.assertEqual(state, "NORMAL")


if __name__ == "__main__":
    unittest.main()


class TestStateLatching(unittest.TestCase):
    """State latching prevents flickering after fall detection."""

    def _make_det(self, x1=10, y1=10, x2=30, y2=90):
        return {
            "kpts": _kpts_from_bbox(x1, y1, x2, y2),
            "conf": np.ones(17, dtype=np.float32) * 0.9,
            "bbox": np.array([x1, y1, x2, y2], dtype=np.float32),
        }

    def _fill_warmup(self, tm, n=30):
        """Fill the sliding window past the 30-frame warmup."""
        for i in range(n):
            tm.update(self._make_det(), img_h=100, frame_idx=i)

    def test_latching_prevents_flickering(self):
        """After 3 consecutive FALLING frames, state should stay FALLEN
        even if the model reverts to NORMAL on subsequent frames."""
        # FlickeringLSTM: FALLING for 5 frames, then NORMAL forever
        call_count = [0]

        class FlickeringLSTM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(5, 4)
            def forward(self, x):
                call_count[0] += 1
                logits = torch.zeros(x.shape[0], 4)
                # First 5 calls: FALLING with high conf
                if call_count[0] <= 5:
                    logits[:, 2] = 5.0  # FALLING (index 2)
                # Then: NORMAL with high conf
                else:
                    logits[:, 0] = 5.0  # NORMAL (index 0)
                return logits

        lstm = FlickeringLSTM()
        tm = TrackManager(1, lstm, conf_thresh=0.25)
        self._fill_warmup(tm)

        # Now simulate: 5 FALLING frames (should lock after 3)
        states = []
        for i in range(30, 50):
            state, _, _, _ = tm.update(self._make_det(), img_h=100, frame_idx=i)
            states.append(state)

        # After 3 consecutive FALLING â†’ locked to FALLEN
        # Frames 30-34: FALLING (5 calls), then NORMAL (calls 6+)
        # Frames 33+: should be locked to FALLEN
        self.assertIn("FALLEN", states, "Should have entered FALLEN state")
        # Once locked, it should STAY FALLEN even though model says NORMAL
        locked_states = states[5:]  # after model switches to NORMAL
        self.assertTrue(
            all(s == "FALLEN" for s in locked_states),
            f"Should stay FALLEN after lock, got: {locked_states[:10]}..."
        )

    def test_recovery_after_sustained_normal(self):
        """After locking to FALLEN, recovery to NORMAL should require
        sustained NORMAL predictions (20+ frames)."""
        call_count = [0]

        class FallThenRecoverLSTM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(5, 4)
            def forward(self, x):
                call_count[0] += 1
                logits = torch.zeros(x.shape[0], 4)
                # Calls 1-5: FALLING (index 2)
                if call_count[0] <= 5:
                    logits[:, 2] = 5.0
                # Calls 6+: NORMAL (index 0)
                else:
                    logits[:, 0] = 5.0
                return logits

        lstm = FallThenRecoverLSTM()
        tm = TrackManager(1, lstm, conf_thresh=0.25)
        self._fill_warmup(tm)

        # Run 50 frames after warmup
        states = []
        for i in range(30, 80):
            state, _, _, _ = tm.update(self._make_det(), img_h=100, frame_idx=i)
            states.append(state)

        # Due to EMA smoothing, it takes a few frames for FALLING to dominate.
        # Eventually: FALLEN lock should activate, then persist, then recover.
        self.assertIn("FALLEN", states, "Should eventually lock to FALLEN")
        first_fallen = states.index("FALLEN")
        # After locking, should stay FALLEN for a while (model reverts to NORMAL but latch holds)
        post_lock = states[first_fallen + 1:]
        n_fallen = sum(1 for s in post_lock if s == "FALLEN")
        self.assertGreaterEqual(n_fallen, 15, "Should stay FALLEN for many frames after lock")
        # Should eventually recover (20 consecutive NORMAL, unlock)
        self.assertEqual(states[-1], "NORMAL", "Should recover to NORMAL after 20 NORMAL frames")

    def test_flicker_during_warmup_no_lock(self):
        """Latching should not engage during the 30-frame warmup period."""
        call_count = [0]

        class WarmupFlickerLSTM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(5, 4)
            def forward(self, x):
                call_count[0] += 1
                logits = torch.zeros(x.shape[0], 4)
                # Alternate FALLING and NORMAL every frame
                if call_count[0] % 2 == 0:
                    logits[:, 2] = 5.0  # FALLING (index 2)
                else:
                    logits[:, 0] = 5.0  # NORMAL (index 0)
                return logits

        lstm = WarmupFlickerLSTM()
        tm = TrackManager(1, lstm, conf_thresh=0.25)

        # During warmup, latching should not engage
        states = []
        for i in range(20):
            state, _, _, _ = tm.update(self._make_det(), img_h=100, frame_idx=i)
            states.append(state)

        # No FALLEN should persist since model alternates and warmup does not lock
        self.assertFalse(tm._fall_locked, "Should not be locked during warmup")


if __name__ == "__main__":
    unittest.main()
