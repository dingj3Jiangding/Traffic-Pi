import argparse
import time
from dataclasses import dataclass
from typing import Union

import cv2

from .counter import TrafficCounter
from .detector import Detector
from .input_source import VideoSource
from .renderer import Renderer


@dataclass(frozen=True)
class AppConfig:
    source: Union[int, str]
    model: str
    conf: float
    imgsz: int
    show_fps: bool
    print_interval: float
    max_read_failures: int


def parse_source(source: str) -> Union[int, str]:
    try:
        return int(source)
    except ValueError:
        pass
    return source


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Raspberry Pi 5 road traffic detection MVP with OpenCV + YOLOv8."
    )
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0) or video file path.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.set_defaults(show_fps=True)
    parser.add_argument("--show-fps", dest="show_fps", action="store_true", help="Show FPS overlay.")
    parser.add_argument("--no-show-fps", dest="show_fps", action="store_false", help="Hide FPS overlay.")
    parser.add_argument(
        "--print-interval",
        type=float,
        default=1.0,
        help="Seconds between terminal stats prints.",
    )
    parser.add_argument(
        "--max-read-failures",
        type=int,
        default=30,
        help="Exit after N consecutive frame read failures.",
    )
    return parser


def parse_args() -> AppConfig:
    args = build_parser().parse_args()
    return AppConfig(
        source=parse_source(args.source),
        model=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        show_fps=args.show_fps,
        print_interval=args.print_interval,
        max_read_failures=args.max_read_failures,
    )


def run(config: AppConfig) -> None:
    try:
        source = VideoSource(config.source)
    except Exception as exc:
        raise RuntimeError(
            "Camera/video source initialization failed. "
            "For USB camera, verify cable, index, and user permission."
        ) from exc

    try:
        detector = Detector(model_path=config.model, conf=config.conf, imgsz=config.imgsz)
    except Exception as exc:
        source.release()
        raise RuntimeError(
            "Model initialization failed. "
            "Install ultralytics and ensure model path is correct, e.g. yolov8n.pt."
        ) from exc

    counter = TrafficCounter()
    renderer = Renderer(show_fps=config.show_fps)

    cv2.namedWindow("Traffic Detection Demo", cv2.WINDOW_NORMAL)

    last_frame_ts = time.time()
    last_print_ts = 0.0
    read_failures = 0

    try:
        while True:
            ok, frame = source.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= config.max_read_failures:
                    raise RuntimeError(
                        f"Frame read failed {read_failures} times in a row. Exiting."
                    )
                continue

            read_failures = 0

            detections = detector.infer(frame)
            summary = counter.count(detections)

            now = time.time()
            dt = max(now - last_frame_ts, 1e-6)
            fps = 1.0 / dt
            last_frame_ts = now

            annotated = renderer.draw(frame, detections, summary, fps)
            cv2.imshow("Traffic Detection Demo", annotated)

            if now - last_print_ts >= config.print_interval:
                last_print_ts = now
                print(
                    f"[stats] total={summary.total} "
                    f"car={summary.by_class.get('car', 0)} "
                    f"bus={summary.by_class.get('bus', 0)} "
                    f"truck={summary.by_class.get('truck', 0)} "
                    f"motorcycle={summary.by_class.get('motorcycle', 0)} "
                    f"bicycle={summary.by_class.get('bicycle', 0)} "
                    f"fps={fps:.1f}"
                )

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
    finally:
        source.release()
        cv2.destroyAllWindows()


def main() -> None:
    config = parse_args()
    run(config)


if __name__ == "__main__":
    main()
