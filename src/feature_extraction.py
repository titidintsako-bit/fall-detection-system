"""5 biomechanical features from 17 COCO keypoints (YOLO11-Pose).

Keypoints: 0 nose, 5/6 shoulders, 11/12 hips (Ultralytics/COCO order).
Features per frame:
  0 body_posture: hip->nose angle vs vertical (0 upright, 1 horizontal)
  1 body_height: bbox center y / image_h (standing lower, fallen nearer 1)
  2 movement_speed: |delta center y| per frame, clipped
  3 body_shape: bbox w/h clipped to 4, then /4
  4 detection_quality: mean keypoint confidence
"""
import numpy as np


def extract_features(keypoints, conf, bbox, prev_center_y=None, img_h=640):
    keypoints = np.asarray(keypoints, dtype=np.float32)
    conf = np.asarray(conf, dtype=np.float32)
    bbox = np.asarray(bbox, dtype=np.float32)

    nose = keypoints[0]
    hip_center = (keypoints[11] + keypoints[12]) / 2.0
    vec = nose - hip_center
    norm = float(np.linalg.norm(vec)) + 1e-6
    cos_angle = np.clip(vec[1] / norm, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))
    angle = float(np.clip(angle, 0.0, 90.0) / 90.0)

    x1, y1, x2, y2 = bbox
    w, h = (x2 - x1), (y2 - y1)
    cy = float((y1 + y2) / 2.0)
    height_norm = cy / (float(img_h) + 1e-6)
    shape = float(np.clip(w / (h + 1e-6), 0.0, 4.0) / 4.0)
    quality = float(np.mean(conf)) if conf.size else 0.0
    speed = 0.0
    if prev_center_y is not None:
        speed = float(np.clip(abs(cy - prev_center_y) / 50.0, 0.0, 1.0))
    feats = np.array([angle, height_norm, speed, shape, quality], dtype=np.float32)
    return feats, cy
