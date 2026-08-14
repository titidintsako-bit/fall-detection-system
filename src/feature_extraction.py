"""5 biomechanical features from 17 COCO keypoints (YOLO11-Pose)
Keypoints: 0 nose, 5/6 shoulders, 11/12 hips, etc. (Ultralytics order)
Features per frame:
  0 body_posture: angle hip->nose vs vertical (0 upright ~9°, 90 fallen ~75°)
  1 body_height: center y / image_h (high standing, low fallen)
  2 movement_speed: delta center y per frame
  3 body_shape: bbox w/h (0.5 tall vs 2.5 wide)
  4 detection_quality: mean kpt confidence
"""
import numpy as np

def extract_features(keypoints, conf, bbox, prev_center_y=None, img_h=640):
    # keypoints: (17,2) xy, conf: (17), bbox: (x1,y1,x2,y2)
    nose = keypoints[0]
    l_hip, r_hip = keypoints[11], keypoints[12]
    hip_center = (l_hip + r_hip) / 2
    vec = nose - hip_center
    # posture angle vs vertical (0,1)
    norm = np.linalg.norm(vec) + 1e-6
    cos_angle = np.clip(vec[1] / norm, -1, 1)  # y component
    angle = np.degrees(np.arccos(cos_angle))  # 0 vertical, 90 horizontal
    angle = np.clip(angle, 0, 90) / 90.0  # normalized 0-1

    x1, y1, x2, y2 = bbox
    w, h = (x2 - x1), (y2 - y1)
    cx, cy = (x1 + x2)/2, (y1 + y2)/2
    height_norm = cy / (img_h + 1e-6)  # 0 top, 1 bottom
    shape = np.clip(w / (h + 1e-6), 0, 4) / 4.0
    quality = float(np.mean(conf))
    speed = 0.0
    if prev_center_y is not None:
        speed = np.clip(abs(cy - prev_center_y) / 50.0, 0, 1)
    return np.array([angle, height_norm, speed, shape, quality], dtype=np.float32), cy
