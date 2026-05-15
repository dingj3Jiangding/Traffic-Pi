from typing import Optional, Protocol

import cv2
import numpy as np

from .types import CountSummary, Detections


class FrameVisualizer(Protocol):
    def draw(
        self,
        frame: np.ndarray,
        detections: Detections,
        summary: CountSummary,
    ) -> np.ndarray:
        ...


class Renderer:
    def __init__(
        self,
        show_fps: bool = True,
        congestion_visualizer: Optional[FrameVisualizer] = None,
    ) -> None:
        self.show_fps = show_fps
        self.congestion_visualizer = congestion_visualizer

    def draw(
        self,
        frame: np.ndarray,
        detections: Detections,
        count_summary: CountSummary,
        fps: float,
    ) -> np.ndarray:
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            label = f"{det.cls_name} {det.conf:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

        self._draw_stats_panel(annotated, count_summary, fps)
        if self.congestion_visualizer is not None:
            annotated = self.congestion_visualizer.draw(annotated, detections, count_summary)
        return annotated

    def _draw_stats_panel(self, frame: np.ndarray, summary: CountSummary, fps: float) -> None:
        panel_h = 140
        panel_w = 360
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        y = 35
        cv2.putText(
            frame,
            f"Vehicles in frame: {summary.total}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        y += 28
        for cls_name in ["car", "bus", "truck", "motorcycle", "bicycle"]:
            count = summary.by_class.get(cls_name, 0)
            cv2.putText(
                frame,
                f"{cls_name}: {count}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            y += 21

        if self.show_fps:
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (230, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 255, 80),
                2,
                cv2.LINE_AA,
            )
