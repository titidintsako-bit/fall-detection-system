"""5 biomechanical features from 17 COCO keypoints (YOLO11-Pose).

Keypoints: 0 nose, 5/6 shoulders, 11/12 hips (Ultralytics/COCO order).
Features per frame (matching upstream bakhtiyorjondadajonov):
  0 body_angle: hip->nose angle vs vertical (0 upright, 0.5 horizontal, ÷180)
  1 cog_height: hip center y / image_h (0 top, 1 bottom)
  2 vertical_velocity: signed delta cog_height (-1 to 1, + = moving down)
  3 bbox_aspect_ratio: bbox w/h clamped to [0, 5]
  4 keypoint_confidence: mean of 17 keypoint confidences
"""
import math

import numpy as np


def extract_features(keypoints, conf, bbox, prev_cog_height=None, img_h=640):
    keypoints = np.asarray(keypoints, dtype=np.float32)
    conf = np.asarray(conf, dtype=np.float32)
    bbox = np.asarray(bbox, dtype=np.float32)

    # --- body angle (match upstream atan2 + ÷180) ---
    nose = keypoints[0]
    hip_center = (keypoints[11] + keypoints[12]) / 2.0
    dx = float(nose[0] - hip_center[0])
    dy = float(hip_center[1] - nose[1])  # hip_y - nose_y (Y inverted)
    angle_rad = math.atan2(abs(dx), dy) if (dx != 0 or dy != 0) else 0.0
    angle = float(np.clip(math.degrees(angle_rad), 0.0, 180.0) / 180.0)

    # --- cog height (hip center / frame height, 0=top 1=bottom) ---
    cy = float((bbox[1] + bbox[3]) / 2.0)
    cog_height = float(np.clip(cy / (float(img_h) + 1e-6), 0.0, 1.0))

    # --- vertical velocity (signed, + = moving down) ---
    velocity = 0.0
    if prev_cog_height is not None:
        velocity = float(np.clip(cog_height - prev_cog_height, -1.0, 1.0))

    # --- bbox aspect ratio (clamped 0-5, no /4) ---
    w = float(bbox[2] - bbox[0])
    h = float(bbox[3] - bbox[1])
    shape = float(np.clip(w / (h + 1e-6), 0.0, 5.0))

    # --- keypoint confidence ---
    quality = float(np.clip(np.mean(conf), 0.0, 1.0)) if conf.size else 0.0

    feats = np.array([angle, cog_height, velocity, shape, quality], dtype=np.float32)
    return feats, cog_height
