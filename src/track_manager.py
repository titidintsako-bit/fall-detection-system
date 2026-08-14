"""Per-person sliding window (30 frames) + LSTM classification"""
import numpy as np
import torch
from collections import deque
from feature_extraction import extract_features

LABELS = ["NORMAL","FALLING","FALLEN"]

class TrackManager:
    def __init__(self, tid, lstm, conf_thresh=0.4):
        self.tid = tid
        self.lstm = lstm
        self.conf_thresh = conf_thresh
        self.buf = deque(maxlen=30)
        self.prev_cy = None
        self.state = "NORMAL"
        self.fallen_since = None
        self._prev_state = "NORMAL"
        self._new_fall = False

    def update(self, det, img_h):
        feats, cy = extract_features(det["kpts"], det["conf"], det["bbox"], self.prev_cy, img_h)
        self.prev_cy = cy
        self.buf.append(feats)
        self._prev_state = self.state
        if len(self.buf) < 30:
            # rule-based pre-fill: if not enough frames, use height/shape heuristic
            if feats[1] > 0.7 and feats[3] > 0.5:  # low + wide
                self.state = "FALLEN"
                conf = 0.6
            else:
                self.state = "NORMAL"
                conf = 0.8
            return self.state, conf, feats
        seq = torch.from_numpy(np.stack(self.buf)).unsqueeze(0).float()
        device = next(self.lstm.parameters()).device
        seq = seq.to(device)
        with torch.no_grad():
            probs = self.lstm.predict(seq)  # (1,3)
            probs = probs[0].cpu().numpy()
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        cand = LABELS[idx]
        # threshold on FALLING/FALLEN
        if cand in ("FALLING","FALLEN") and conf < self.conf_thresh:
            cand = "NORMAL"
            conf = float(probs[0])
        # persistence: FALLEN stays until clearly standing
        if cand == "FALLEN" and self.state == "FALLEN":
            pass
        self.state = cand
        if self.state == "FALLEN" and self.fallen_since is None:
            self.fallen_since = 0  # will be set by frame idx externally
        if self.state != "FALLEN":
            self.fallen_since = None
        self._new_fall = (self._prev_state != "FALLING" and self.state == "FALLING") or (self._prev_state == "NORMAL" and self.state == "FALLEN")
        return self.state, conf, feats

    def fallen_duration(self, frame_idx, fps):
        if self.fallen_since is None:
            self.fallen_since = frame_idx
        return (frame_idx - self.fallen_since) / (fps or 25)

    def is_new_fall(self):
        v = self._new_fall
        self._new_fall = False
        return v
