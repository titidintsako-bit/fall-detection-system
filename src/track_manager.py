"""Per-person sliding window (30 frames) + LSTM classification.

State latching prevents flickering: once a fall is confirmed for
MIN_CONFIRM_FRAMES consecutive frames, the state locks to FALLEN and
only recovers after RECOVERY_FRAMES consecutive NORMAL predictions.

Temporal smoothing (EMA) on softmax probabilities reduces frame-to-frame jitter.
"""
from collections import deque

import numpy as np
import torch

from src.feature_extraction import extract_features

LABELS = ["NORMAL", "SITTING", "FALLING", "FALLEN"]

# --- latching parameters ---
MIN_CONFIRM_FRAMES = 3    # consecutive fall-classified frames to lock
RECOVERY_FRAMES = 20      # consecutive NORMAL frames to unlock from FALLEN
SITTING_CONFIRM_FRAMES = 5  # consecutive sitting frames before confirming
SITTING_RECOVERY_FRAMES = 15

# --- temporal smoothing ---
EMA_ALPHA = 0.4  # smoothing factor (0 = no update, 1 = no smoothing)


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
        self._new_sit = False

        # --- latching state ---
        self._fall_locked = False
        self._fall_confirm_count = 0
        self._normal_recovery_count = 0

        self._sit_locked = False
        self._sit_confirm_count = 0
        self._sit_recovery_count = 0

        # --- temporal smoothing ---
        self._smoothed_probs = np.array([0.8, 0.1, 0.05, 0.05], dtype=np.float32)

    def _smooth_probs(self, raw_probs):
        """Exponential moving average on softmax probabilities."""
        self._smoothed_probs = EMA_ALPHA * raw_probs + (1 - EMA_ALPHA) * self._smoothed_probs
        # Re-normalize to sum to 1
        s = self._smoothed_probs.sum()
        if s > 0:
            self._smoothed_probs /= s
        return self._smoothed_probs.copy()

    def update(self, det, img_h, frame_idx=0):
        feats, cog_h = extract_features(det["kpts"], det["conf"], det["bbox"], self.prev_cog_height, img_h)
        self.prev_cog_height = cog_h
        self.buf.append(feats)
        self._prev_state = self.state

        if len(self.buf) < 30:
            # --- warmup heuristic (4-class) ---
            if feats[1] > 0.7 and feats[3] > 0.5:
                self.state = "FALLEN"
                conf = 0.6
                probs = _probs_dict([0.1, 0.1, 0.1, 0.7])
            elif feats[1] > 0.55 and feats[3] > 0.4:
                self.state = "SITTING"
                conf = 0.5
                probs = _probs_dict([0.2, 0.5, 0.1, 0.2])
            else:
                self.state = "NORMAL"
                conf = 0.8
                probs = _probs_dict([0.8, 0.1, 0.05, 0.05])
            self._commit_transition(frame_idx)
            return self.state, conf, feats, probs

        # --- run the LSTM ---
        seq = torch.from_numpy(np.stack(self.buf)).unsqueeze(0).float()
        with torch.no_grad():
            # Handle both PyTorch models and ONNX wrapper
            if hasattr(self.lstm, 'parameters'):
                device = next(self.lstm.parameters()).device
                seq = seq.to(device)
                logits = self.lstm.forward(seq)
                raw = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
            else:
                # ONNX wrapper — predict() returns softmax probs directly
                probs_tensor = self.lstm.predict(seq)
                raw = probs_tensor[0].detach().cpu().numpy()

        # --- temporal smoothing ---
        smoothed = self._smooth_probs(raw)
        idx = int(np.argmax(smoothed))
        conf = float(smoothed[idx])
        cand = LABELS[idx]

        # --- confidence gating: demote low-confidence predictions ---
        if cand in ("FALLING", "FALLEN", "SITTING") and conf < self.conf_thresh:
            cand = "NORMAL"
            conf = float(smoothed[0])
            idx = 0

        # --- apply latching ---
        if self._fall_locked:
            # While fall-locked, only allow recovery after sustained NORMAL/SITTING
            if cand in ("NORMAL", "SITTING"):
                self._normal_recovery_count += 1
                if self._normal_recovery_count >= RECOVERY_FRAMES:
                    self._fall_locked = False
                    self._fall_confirm_count = 0
                    self._normal_recovery_count = 0
            else:
                self._normal_recovery_count = 0
            if self._fall_locked:
                self.state = "FALLEN"
                conf = float(smoothed[3])
            else:
                self.state = cand
        elif self._sit_locked:
            # While sitting-locked, allow recovery to NORMAL
            if cand == "NORMAL":
                self._sit_recovery_count += 1
                if self._sit_recovery_count >= SITTING_RECOVERY_FRAMES:
                    self._sit_locked = False
                    self._sit_confirm_count = 0
                    self._sit_recovery_count = 0
            elif cand in ("FALLING", "FALLEN"):
                # Transition from sitting to falling — break sit lock
                self._sit_locked = False
                self._sit_confirm_count = 0
                self._sit_recovery_count = 0
                # Fall through to fall detection below
            else:
                self._sit_recovery_count = 0
            if self._sit_locked:
                self.state = "SITTING"
                conf = float(smoothed[1])
            else:
                self.state = cand
        else:
            # Not locked — track consecutive predictions
            if cand in ("FALLING", "FALLEN"):
                self._fall_confirm_count += 1
                self._normal_recovery_count = 0
                self._sit_confirm_count = 0
                if self._fall_confirm_count >= MIN_CONFIRM_FRAMES:
                    self._fall_locked = True
                    self.state = "FALLEN"
                    conf = float(smoothed[3])
                else:
                    self.state = cand
            elif cand == "SITTING":
                self._sit_confirm_count += 1
                self._fall_confirm_count = 0
                self._normal_recovery_count = 0
                if self._sit_confirm_count >= SITTING_CONFIRM_FRAMES:
                    self._sit_locked = True
                    self.state = "SITTING"
                    conf = float(smoothed[1])
                else:
                    self.state = cand
            else:
                self._fall_confirm_count = 0
                self._sit_confirm_count = 0
                self._normal_recovery_count = 0
                self.state = cand

        self._commit_transition(frame_idx)
        return self.state, conf, feats, _probs_dict(smoothed)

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
        self._new_sit = (
            self._prev_state == "NORMAL" and self.state == "SITTING"
        )

    def fallen_duration(self, frame_idx, fps):
        if self.fallen_since is None:
            return 0.0
        return (frame_idx - self.fallen_since) / float(fps or 25)

    def is_new_fall(self):
        v = self._new_fall
        self._new_fall = False
        return v

    def is_new_sit(self):
        v = self._new_sit
        self._new_sit = False
        return v
