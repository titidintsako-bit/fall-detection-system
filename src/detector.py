"""YOLO11-Pose + BoT-SORT wrapper (ultralytics)."""
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BOTSORT_YAML = _REPO_ROOT / "configs" / "botsort.yaml"


class PoseTracker:
    def __init__(self, model="yolo11n-pose.pt", device="auto", conf=0.25):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("ultralytics not installed: pip install ultralytics")
        import torch

        if device in ("cpu", "cuda"):
            dev = device
        else:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        if not _BOTSORT_YAML.is_file():
            raise SystemExit(f"BoT-SORT config not found: {_BOTSORT_YAML}")
        self.tracker_cfg = _BOTSORT_YAML
        self.model = YOLO(model)
        self.device = dev
        self.conf = conf

    def track(self, frame):
        res = self.model.track(
            frame,
            persist=True,
            tracker=str(self.tracker_cfg),
            conf=self.conf,
            verbose=False,
            device=self.device,
        )
        if not res or res[0].boxes is None or res[0].boxes.id is None:
            return []
        r = res[0]
        ids = r.boxes.id.cpu().numpy().astype(int)
        boxes = r.boxes.xyxy.cpu().numpy()
        kpts = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
        confs = (
            r.keypoints.conf.cpu().numpy()
            if r.keypoints is not None and r.keypoints.conf is not None
            else None
        )
        out = []
        for i, tid in enumerate(ids):
            bbox = boxes[i]
            kp = kpts[i] if kpts is not None else np.zeros((17, 2), dtype=np.float32)
            cf = confs[i] if confs is not None else np.ones(17, dtype=np.float32) * 0.9
            out.append({"id": int(tid), "bbox": bbox, "kpts": kp, "conf": cf})
        return out
