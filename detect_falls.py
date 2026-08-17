"""CLI entry point — YOLO11-Pose + BoT-SORT + LSTM fall detection.

Usage:
  python detect_falls.py --input data/ward.mp4 --output output/ward_result.mp4
      --json-log output/ward_events.json --csv-log output/ward_frames.csv --device cpu
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline import FallPipeline  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description="Real-time fall detection (YOLO11-Pose + BoT-SORT + LSTM)"
    )
    p.add_argument("--input", required=True, help="Input video file")
    p.add_argument("--output", default=None, help="Output annotated video (mp4)")
    p.add_argument("--json-log", default=None, help="JSON event + per-frame log path")
    p.add_argument("--csv-log", default=None, help="Flat per-frame CSV log path")
    p.add_argument("--confidence", type=float, default=0.25, help="Fall confidence threshold")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--model", default="models/checkpoints/best.pth", help="LSTM checkpoint")
    p.add_argument("--yolo-model", default="yolo11n-pose.pt", help="YOLO pose weights")
    return p.parse_args()


def main():
    args = parse_args()
    src = Path(args.input)
    if not src.exists():
        sys.exit(
            f"Input not found: {src}\n"
            "Place a video at that path, e.g. data/ward.mp4"
        )
    pipe = FallPipeline(
        yolo_model=args.yolo_model,
        lstm_ckpt=args.model,
        device=args.device,
        conf_thresh=args.confidence,
    )
    result = pipe.process_video(
        str(src),
        output_path=args.output,
        json_path=args.json_log,
        csv_path=args.csv_log,
    )
    summary = result["summary"]
    print(json.dumps(summary, indent=2))
    first = summary.get("first_fall_timestamp")
    max_p = float(summary.get("max_fallen_prob") or 0.0)
    print(f"first fall: {first if first is not None else 'none'} | max FALLEN prob: {max_p:.3f}")
    if args.output:
        print(f"video -> {args.output}")
    if args.json_log:
        print(f"events -> {args.json_log}")
    if args.csv_log:
        print(f"csv -> {args.csv_log}")
    if summary.get("total_falls", 0) == 0:
        print(
            f"No falls detected (max FALLEN prob {max_p:.3f}). "
            "YOLO11-Pose is required for detect_falls.py — if no person boxes appear, "
            "install ultralytics and confirm the pose model loaded. "
            "scripts/demo_success.py is contour/synthetic only and is not a substitute."
        )


if __name__ == "__main__":
    main()
