"""CLI entry point — replicate bakhtiyorjondadajonov/fall-detection-vison

Usage:
  python detect_falls.py --input your_video.mp4 --output result.mp4 --json-log events.json
  python detect_falls.py --input your_video.mp4 --output result.mp4 --confidence 0.4 --device cuda

Outputs:
  1) Annotated video (skeletons, boxes, FALLING/FALLEN labels, timer)
  2) JSON event log {"events": [{"track_id":1,"start_frame":114,"confidence":0.84}], "summary": {...}}

Pipeline: YOLO11-Pose -> BoT-SORT -> 5 features -> LSTM (30 frames) -> 3 states
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import FallPipeline

def parse_args():
    p = argparse.ArgumentParser(description="Real-time fall detection (YOLO11-Pose + BoT-SORT + LSTM)")
    p.add_argument("--input", required=True, help="Input video file")
    p.add_argument("--output", default=None, help="Output annotated video (mp4)")
    p.add_argument("--json-log", default=None, help="JSON event log path")
    p.add_argument("--confidence", type=float, default=0.40, help="Fall confidence threshold")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--model", default="models/checkpoints/best.pth", help="LSTM checkpoint")
    p.add_argument("--yolo-model", default="yolo11n-pose.pt", help="YOLO pose weights (auto-downloaded)")
    return p.parse_args()

def main():
    args = parse_args()
    src = Path(args.input)
    if not src.exists():
        sys.exit(f"Input not found: {src}  -> put your production-line video in data/ and use --input data/your.mp4")
    pipe = FallPipeline(
        yolo_model=args.yolo_model,
        lstm_ckpt=args.model,
        device=args.device,
        conf_thresh=args.confidence,
    )
    result = pipe.process_video(str(src), output_path=args.output, json_path=args.json_log)
    print(json.dumps(result["summary"], indent=2))
    if args.output:
        print(f"video -> {args.output}")
    if args.json_log:
        print(f"events -> {args.json_log}")
    # manual hint
    if result["summary"]["total_falls"] == 0:
        print("No falls detected — try --confidence 0.25 or check video contains a clear fall (person fully visible, >1 sec)")

if __name__ == "__main__":
    main()
