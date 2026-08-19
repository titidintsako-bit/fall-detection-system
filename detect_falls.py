"""CLI entry point — YOLO11-Pose + BoT-SORT + LSTM fall detection.

Usage:
  python detect_falls.py --input data/ward.mp4 --output output/ward_result.mp4 --device cpu
"""
import argparse
import json
import sys
from pathlib import Path

from src.pipeline import FallPipeline


def parse_args():
    p = argparse.ArgumentParser(
        description="Real-time fall detection (YOLO11-Pose + BoT-SORT + LSTM)"
    )
    p.add_argument("--input", required=True, help="Input video file")
    p.add_argument("--output", default=None, help="Output annotated video (mp4)")
    p.add_argument(
        "--json-log",
        default=None,
        help="Results JSON (events + per-frame rows + summary). "
        "Default: next to --output, same stem, .json",
    )
    p.add_argument("--confidence", type=float, default=0.25, help="Fall confidence threshold")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--model", default="models/checkpoints/best.pth", help="LSTM checkpoint (.pth or .onnx)")
    p.add_argument("--yolo-model", default="yolo11n-pose.pt", help="YOLO pose weights")
    p.add_argument(
        "--onnx",
        default=None,
        help="Path to ONNX model — overrides --model. "
        "Train with: python scripts/train_lstm.py --export-onnx models/checkpoints/best.onnx",
    )
    return p.parse_args()


def default_json_path(output_path):
    if not output_path:
        return Path("output") / "ward_result.json"
    p = Path(output_path)
    return p.with_suffix(".json")


def main():
    args = parse_args()
    src = Path(args.input)
    if not src.exists():
        sys.exit(
            f"Input not found: {src}\n"
            "Place a video at that path, e.g. data/ward.mp4"
        )
    json_path = Path(args.json_log) if args.json_log else default_json_path(args.output)
    lstm_path = args.onnx if args.onnx else args.model
    pipe = FallPipeline(
        yolo_model=args.yolo_model,
        lstm_ckpt=lstm_path,
        device=args.device,
        conf_thresh=args.confidence,
    )
    result = pipe.process_video(
        str(src),
        output_path=args.output,
        json_path=str(json_path),
    )
    summary = result["summary"]
    print(json.dumps(summary, indent=2))
    first = summary.get("first_fall_timestamp")
    max_p = float(summary.get("max_fallen_prob") or 0.0)
    print(f"first fall: {first if first is not None else 'none'} | max FALLEN prob: {max_p:.3f}")
    if args.output:
        print(f"video -> {args.output}")
    print(f"results -> {json_path}")
    if summary.get("total_falls", 0) == 0:
        print(
            f"No falls detected (max FALLEN prob {max_p:.3f}). "
            "YOLO11-Pose is required for detect_falls.py — if no person boxes appear, "
            "install ultralytics and confirm the pose model loaded. "
            "scripts/demo_success.py is contour/synthetic only and is not a substitute."
        )


if __name__ == "__main__":
    main()
