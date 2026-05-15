import argparse
import time
from typing import Union

import cv2

from traffic_demo import CongestionVisualizer, Detector, Renderer, TrafficCounter, VideoSource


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
    parser.add_argument(
        "--camera-backend",
        default="auto",
        choices=["auto", "opencv", "picamera2"],
        help="Video source backend. auto prefers picamera2 for integer camera indices.",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--show-fps", type=str2bool, default=True, help="Whether to draw FPS")
    parser.add_argument(
        "--show-congestion",
        type=str2bool,
        default=False,
        help="Whether to draw congestion level bar and vehicle-area overlay",
    )
    parser.add_argument(
        "--congestion-medium",
        type=int,
        default=3,
        help="Vehicle count threshold for medium congestion",
    )
    parser.add_argument(
        "--congestion-high",
        type=int,
        default=6,
        help="Vehicle count threshold for high congestion",
    )
    parser.add_argument(
        "--display",
        type=str2bool,
        default=True,
        help="Whether to open an OpenCV window (set false for SSH/headless runs).",
    )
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
    congestion_visualizer = (
        CongestionVisualizer(
            medium_threshold=args.congestion_medium,
            high_threshold=args.congestion_high,
        )
        if args.show_congestion
        else None
    )
    renderer = Renderer(
        show_fps=args.show_fps,
        congestion_visualizer=congestion_visualizer,
    )
    video_source = VideoSource(source, backend=args.camera_backend)

    window_name = "Road Traffic Detection MVP"
    if args.display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print(
        f"[INFO] source={args.source} backend={video_source.backend_name} "
        f"display={'on' if args.display else 'off'} "
        f"congestion={'on' if args.show_congestion else 'off'}"
    )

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

            if args.display:
                cv2.imshow(window_name, annotated)

            if now - last_print >= args.print_interval:
                by_class = ", ".join(
                    f"{k}:{summary.by_class.get(k, 0)}"
                    for k in ["car", "bus", "truck", "motorcycle", "bicycle"]
                )
                print(f"[STATS] total={summary.total} | {by_class} | fps={fps:.1f}")
                last_print = now

            if args.display:
                key = cv2.waitKey(1) & 0xFF
                if key in {27, ord("q")}:
                    return 0
    finally:
        video_source.release()
        if args.display:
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
