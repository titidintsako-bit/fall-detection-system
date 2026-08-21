"""End-to-end pipeline: YOLO11-Pose + BoT-SORT -> features -> LSTM -> video/json."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.detector import PoseTracker
from src.track_manager import TrackManager

_ROOT = Path(__file__).resolve().parents[1]

LABELS = ["NORMAL", "SITTING", "FALLING", "FALLEN"]
COLORS = {
    "NORMAL": (0, 255, 0),
    "SITTING": (255, 200, 0),   # yellow for sitting
    "FALLING": (0, 0, 255),     # red for falling
    "FALLEN": (0, 165, 255),    # orange for fallen
}


def _resolve_ckpt(ckpt):
    p = Path(ckpt)
    if p.is_file():
        return p
    if not p.is_absolute():
        alt = _ROOT / p
        if alt.is_file():
            return alt
        cwd_p = Path.cwd() / p
        if cwd_p.is_file():
            return cwd_p
    return p


class FallPipeline:
    def __init__(
        self,
        yolo_model="yolo11n-pose.pt",
        lstm_ckpt="models/checkpoints/best.pth",
        device="auto",
        conf_thresh=0.25,
    ):
        self.device = self._resolve_device(device)
        self.conf_thresh = conf_thresh
        self.lstm = self._load_lstm(lstm_ckpt)
        self.tracker = PoseTracker(model=yolo_model, device=self.device)
        self.managers = {}

    def _resolve_device(self, d):
        if d == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return d

    def _load_lstm(self, ckpt):
        p = _resolve_ckpt(ckpt)
        if not p.is_file():
            raise SystemExit(
                f"LSTM checkpoint not found: {p}\n"
                f"Train one with: python scripts/train_lstm.py --out {ckpt}"
            )

        # --- ONNX path ---
        if p.suffix == ".onnx":
            from src.onnx_wrapper import OnnxFallDetector

            m = OnnxFallDetector(p)
            print(f"loaded ONNX LSTM {p}")
            return m

        # --- PyTorch path ---
        from models.fall_detector import FallDetector

        map_loc = self.device if self.device in ("cpu", "cuda") else "cpu"
        try:
            blob = torch.load(p, map_location=map_loc, weights_only=False)
        except TypeError:
            blob = torch.load(p, map_location=map_loc)
        except Exception as e:
            raise SystemExit(f"Failed to load LSTM checkpoint {p}: {e}") from e

        if isinstance(blob, dict) and "state_dict" in blob:
            sd = blob["state_dict"]
        elif isinstance(blob, dict) and "model_state_dict" in blob:
            sd = blob["model_state_dict"]
        elif isinstance(blob, dict):
            sd = blob
        else:
            raise SystemExit(f"Unrecognized checkpoint format in {p}")

        # --- key remapping ---
        # Colab upstream names the LayerNorm "layer_norm.*"; our model
        # uses "norm.*".  Rename on the fly so the trained weights load.
        _REMAP = {"layer_norm.weight": "norm.weight", "layer_norm.bias": "norm.bias"}
        sd = {_REMAP.get(k, k): v for k, v in sd.items()}

        m = FallDetector()
        try:
            incompatible = m.load_state_dict(sd, strict=False)
        except Exception as e:
            raise SystemExit(f"Failed to apply LSTM weights from {p}: {e}") from e
        missing = list(getattr(incompatible, "missing_keys", []))
        unexpected = list(getattr(incompatible, "unexpected_keys", []))
        if missing:
            raise SystemExit(
                f"LSTM checkpoint {p} is missing weights: {missing}\n"
                "Refusing to run inference with random/partial weights."
            )
        if unexpected:
            raise SystemExit(
                f"LSTM checkpoint {p} has unexpected keys: {unexpected}\n"
                "Refusing to run inference with mismatched weights."
            )
        m.eval()
        m.to(self.device if self.device == "cuda" else "cpu")
        print(f"loaded LSTM {p}")
        return m

    def process_video(self, input_path, output_path=None, json_path=None):
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise SystemExit(f"cannot open {input_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = None
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(str(out_p), fourcc, fps, (w, h))

        events = []
        frames = []
        frame_idx = 0
        total_falls = 0
        total_sits = 0
        max_fallen_prob = 0.0
        first_fall_timestamp = None
        first_sit_timestamp = None
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                dets = self.tracker.track(frame)
                ts = f"{frame_idx / fps:.2f}s"
                track_rows = []
                for d in dets:
                    tid = d["id"]
                    if tid not in self.managers:
                        self.managers[tid] = TrackManager(tid, self.lstm, self.conf_thresh)
                    state, conf, _feats, probs = self.managers[tid].update(
                        d, frame.shape[0], frame_idx
                    )
                    max_fallen_prob = max(max_fallen_prob, float(probs.get("FALLEN", 0.0)))
                    bbox = [float(v) for v in np.asarray(d["bbox"]).tolist()]
                    track_rows.append(
                        {
                            "id": int(tid),
                            "state": state,
                            "conf": float(conf),
                            "probs": {k: float(v) for k, v in probs.items()},
                            "bbox": bbox,
                        }
                    )
                    x1, y1, x2, y2 = map(int, bbox)
                    color = COLORS.get(state, (255, 255, 255))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    kpts = d.get("kpts")
                    if kpts is not None:
                        for xy in np.asarray(kpts):
                            x, y = float(xy[0]), float(xy[1])
                            if x > 0 or y > 0:
                                cv2.circle(frame, (int(x), int(y)), 3, color, -1)
                    label = f"Person:{tid} {state} {conf:.2f}"
                    if state == "FALLEN":
                        label += f" ({self.managers[tid].fallen_duration(frame_idx, fps):.0f}s)"
                    cv2.putText(
                        frame, label, (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                    )
                    if self.managers[tid].is_new_fall():
                        ev = {
                            "type": "fall",
                            "track_id": int(tid),
                            "start_frame": frame_idx,
                            "timestamp_start": ts,
                            "confidence": float(conf),
                            "probs": {k: float(v) for k, v in probs.items()},
                        }
                        events.append(ev)
                        total_falls += 1
                        if first_fall_timestamp is None:
                            first_fall_timestamp = ts
                    if self.managers[tid].is_new_sit():
                        ev = {
                            "type": "sit",
                            "track_id": int(tid),
                            "start_frame": frame_idx,
                            "timestamp_start": ts,
                            "confidence": float(conf),
                            "probs": {k: float(v) for k, v in probs.items()},
                        }
                        events.append(ev)
                        total_sits += 1
                        if first_sit_timestamp is None:
                            first_sit_timestamp = ts
                frames.append({"frame": frame_idx, "timestamp": ts, "tracks": track_rows})
                cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    f"Falls:{total_falls} Sits:{total_sits} Tracked:{len(dets)}",
                    (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                if out:
                    out.write(frame)
                frame_idx += 1
        finally:
            cap.release()
            if out:
                out.release()

        summary = {
            "total_falls": total_falls,
            "total_sits": total_sits,
            "persons_tracked": len(self.managers),
            "frames": frame_idx,
            "fps": fps,
            "max_fallen_prob": float(max_fallen_prob),
            "first_fall_timestamp": first_fall_timestamp,
            "first_sit_timestamp": first_sit_timestamp,
            "confidence_threshold": float(self.conf_thresh),
        }
        result = {"events": events, "frames": frames, "summary": summary}
        if json_path:
            jp = Path(json_path)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
