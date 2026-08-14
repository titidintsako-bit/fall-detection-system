"""End-to-end pipeline: YOLO11-Pose + BoT-SORT -> features -> LSTM -> video/json
Mirrors bakhtiyorjondadajonov/src/pipeline.py
"""
import cv2
import json
from pathlib import Path
import numpy as np
import torch

from detector import PoseTracker
from feature_extraction import extract_features
from track_manager import TrackManager

LABELS = ["NORMAL", "FALLING", "FALLEN"]
COLORS = {"NORMAL": (0,255,0), "FALLING": (0,0,255), "FALLEN": (0,165,255)}

class FallPipeline:
    def __init__(self, yolo_model="yolo11n-pose.pt", lstm_ckpt="models/checkpoints/best.pth", device="auto", conf_thresh=0.4):
        self.device = self._resolve_device(device)
        self.tracker = PoseTracker(model=yolo_model, device=self.device)
        self.conf_thresh = conf_thresh
        self.lstm = self._load_lstm(lstm_ckpt)
        self.managers = {}  # track_id -> TrackManager

    def _resolve_device(self, d):
        if d == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return d

    def _load_lstm(self, ckpt):
        from models.fall_detector import FallDetector
        m = FallDetector()
        p = Path(ckpt)
        if p.exists():
            try:
                sd = torch.load(p, map_location="cpu")
                sd = sd.get("state_dict", sd)
                m.load_state_dict(sd, strict=False)
                print(f"loaded LSTM {ckpt}")
            except Exception as e:
                print(f"LSTM load failed ({e}), using random weights (demo mode)")
        else:
            print(f"LSTM ckpt not found {ckpt} — demo mode (rule-based fallback)")
        m.eval()
        m.to(self.device if self.device=="cuda" else "cpu")
        return m

    def process_video(self, input_path, output_path=None, json_path=None):
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise SystemExit(f"cannot open {input_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (w,h))
        events = []
        frame_idx = 0
        total_falls = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            dets = self.tracker.track(frame)  # list of {id, bbox, kpts, conf}
            for d in dets:
                tid = d["id"]
                if tid not in self.managers:
                    from track_manager import TrackManager
                    self.managers[tid] = TrackManager(tid, self.lstm, self.conf_thresh)
                state, conf, feats = self.managers[tid].update(d, frame.shape[0])
                # draw
                x1,y1,x2,y2 = map(int, d["bbox"])
                color = COLORS.get(state, (255,255,255))
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                if d.get("kpts") is not None:
                    for (x,y) in d["kpts"]:
                        cv2.circle(frame, (int(x),int(y)), 3, color, -1)
                label = f"ID:{tid} {state} {conf:.2f}"
                if state == "FALLEN":
                    label += f" ({self.managers[tid].fallen_duration(frame_idx, fps):.0f}s)"
                cv2.putText(frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                if self.managers[tid].is_new_fall():
                    events.append({"type":"fall","track_id":tid,"start_frame":frame_idx,"timestamp_start":f"{frame_idx/fps:.2f}s","confidence":float(conf)})
                    total_falls += 1
            # status bar
            cv2.rectangle(frame, (0, h-30), (w, h), (0,0,0), -1)
            cv2.putText(frame, f"Falls:{total_falls} Tracked:{len(dets)}", (10,h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            if out:
                out.write(frame)
            frame_idx += 1
        cap.release()
        if out:
            out.release()
        summary = {"total_falls": total_falls, "persons_tracked": len(self.managers), "frames": frame_idx, "fps": fps}
        if json_path:
            Path(json_path).parent.mkdir(parents=True, exist_ok=True)
            Path(json_path).write_text(json.dumps({"events": events, "summary": summary}, indent=2))
        return {"events": events, "summary": summary}
