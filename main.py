import argparse
import time
from typing import Union

import cv2

from traffic_demo import Detector, Renderer, TrafficCounter, VideoSource


def str2bool(value: str) -> bool:
    value_lower = value.lower()
    if value_lower in {"true", "1", "yes", "y"}:
        return True
    if value_lower in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("show-fps must be true/false")


def parse_source(source: str) -> Union[int, str]:
    return int(source) if source.isdigit() else source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Raspberry Pi road traffic detection MVP")
    parser.add_argument("--source", default="0", help="Camera index or path to video file")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--show-fps", type=str2bool, default=True, help="Whether to draw FPS")
    parser.add_argument(
        "--print-interval",
        type=float,
        default=1.0,
        help="Seconds between terminal statistics output",
    )
    parser.add_argument(
        "--max-read-fails",
        type=int,
        default=30,
        help="Maximum consecutive frame read failures before exit",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    source = parse_source(args.source)
    detector = Detector(model_path=args.model, conf=args.conf, imgsz=args.imgsz)
    counter = TrafficCounter()
    renderer = Renderer(show_fps=args.show_fps)
    video_source = VideoSource(source)

    window_name = "Road Traffic Detection MVP"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_print = time.time()
    last_frame_ts = time.time()
    read_fail_count = 0

    try:
        while True:
            ret, frame = video_source.read()
            if not ret:
                read_fail_count += 1
                if read_fail_count >= args.max_read_fails:
                    print(
                        f"[ERROR] Failed to read frame {read_fail_count} times in a row. "
                        "Exiting."
                    )
                    return 1
                continue

            read_fail_count = 0
            now = time.time()
            delta = now - last_frame_ts
            fps = (1.0 / delta) if delta > 0 else 0.0
            last_frame_ts = now

            detections = detector.infer(frame)
            summary = counter.count(detections)
            annotated = renderer.draw(frame, detections, summary, fps)

            cv2.imshow(window_name, annotated)

            if now - last_print >= args.print_interval:
                by_class = ", ".join(
                    f"{k}:{summary.by_class.get(k, 0)}"
                    for k in ["car", "bus", "truck", "motorcycle", "bicycle"]
                )
                print(f"[STATS] total={summary.total} | {by_class} | fps={fps:.1f}")
                last_print = now

            key = cv2.waitKey(1) & 0xFF
            if key in {27, ord("q")}:
                return 0
    finally:
        video_source.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 1
    except Exception as exc:
        print(
            "[ERROR] Unexpected failure. "
            "Check camera source, model path, and ultralytics/opencv installation."
        )
        print(f"[DETAIL] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
