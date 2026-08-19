"""Per-person sliding window (30 frames) + LSTM classification."""
from collections import deque

import numpy as np
import torch

from src.feature_extraction import extract_features

LABELS = ["NORMAL", "FALLING", "FALLEN"]


def _probs_dict(arr):
    return {k: float(v) for k, v in zip(LABELS, arr)}


class TrackManager:
    def __init__(self, tid, lstm, conf_thresh=0.25):
        self.tid = tid
        self.lstm = lstm
        self.conf_thresh = conf_thresh
        self.buf = deque(maxlen=30)
        self.prev_cog_height = None
        self.state = "NORMAL"
        self.fallen_since = None
        self._prev_state = "NORMAL"
        self._new_fall = False

    def update(self, det, img_h, frame_idx=0):
        feats, cog_h = extract_features(det["kpts"], det["conf"], det["bbox"], self.prev_cog_height, img_h)
        self.prev_cog_height = cog_h
        self.buf.append(feats)
        self._prev_state = self.state

        if len(self.buf) < 30:
            if feats[1] > 0.7 and feats[3] > 0.5:
                self.state = "FALLEN"
                conf = 0.6
                probs = _probs_dict([0.2, 0.2, 0.6])
            else:
                self.state = "NORMAL"
                conf = 0.8
                probs = _probs_dict([0.8, 0.1, 0.1])
            self._commit_transition(frame_idx)
            return self.state, conf, feats, probs

        seq = torch.from_numpy(np.stack(self.buf)).unsqueeze(0).float()
        device = next(self.lstm.parameters()).device
        seq = seq.to(device)
        with torch.no_grad():
            # Use forward() directly + softmax, NOT predict().
            # Upstream predict() returns (class_idx, confidence), not probs.
            logits = self.lstm.forward(seq)
            raw = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        idx = int(np.argmax(raw))
        conf = float(raw[idx])
        cand = LABELS[idx]
        if cand in ("FALLING", "FALLEN") and conf < self.conf_thresh:
            cand = "NORMAL"
            conf = float(raw[0])
        self.state = cand
        self._commit_transition(frame_idx)
        return self.state, conf, feats, _probs_dict(raw)

    def _commit_transition(self, frame_idx):
        if self.state == "FALLEN":
            if self.fallen_since is None:
                self.fallen_since = int(frame_idx)
        else:
            self.fallen_since = None
        self._new_fall = (
            (self._prev_state != "FALLING" and self.state == "FALLING")
            or (self._prev_state == "NORMAL" and self.state == "FALLEN")
        )

    def fallen_duration(self, frame_idx, fps):
        if self.fallen_since is None:
            return 0.0
        return (frame_idx - self.fallen_since) / float(fps or 25)

    def is_new_fall(self):
        v = self._new_fall
        self._new_fall = False
        return v
