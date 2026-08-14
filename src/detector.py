"""YOLO11-Pose + BoT-SORT wrapper (ultralytics)
"""
import cv2
import numpy as np

class PoseTracker:
    def __init__(self, model="yolo11n-pose.pt", device="auto", conf=0.25):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("ultralytics not installed: pip install ultralytics")
        import torch
        dev = device if device in ("cpu","cuda") else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model)
        # BoT-SORT is built into ultralytics track: model.track(..., tracker="botsort.yaml")
        self.device = dev
        self.conf = conf

    def track(self, frame):
        # ultralytics track returns results with .boxes.id and .keypoints
        res = self.model.track(frame, persist=True, tracker="botsort.yaml", conf=self.conf, verbose=False, device=self.device)
        if not res or res[0].boxes is None or res[0].boxes.id is None:
            return []
        r = res[0]
        ids = r.boxes.id.cpu().numpy().astype(int)
        boxes = r.boxes.xyxy.cpu().numpy()
        kpts = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
        confs = r.keypoints.conf.cpu().numpy() if r.keypoints is not None and r.keypoints.conf is not None else None
        out = []
        for i, tid in enumerate(ids):
            bbox = boxes[i]
            kp = kpts[i] if kpts is not None else np.zeros((17,2))
            cf = confs[i] if confs is not None else np.ones(17)*0.9
            out.append({"id": int(tid), "bbox": bbox, "kpts": kp, "conf": cf})
        return out
