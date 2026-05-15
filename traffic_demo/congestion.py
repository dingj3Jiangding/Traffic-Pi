from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from .types import CountSummary, Detections


Color = Tuple[int, int, int]


@dataclass(frozen=True)
class CongestionState:
    label: str
    level: int
    color: Color
    overlay_alpha: float


class CongestionVisualizer:
    def __init__(self, medium_threshold: int = 3, high_threshold: int = 6) -> None:
        if medium_threshold < 1:
            raise ValueError("medium_threshold must be >= 1")
        if high_threshold <= medium_threshold:
            raise ValueError("high_threshold must be greater than medium_threshold")

        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold

    def draw(
        self,
        frame: np.ndarray,
        detections: Detections,
        summary: CountSummary,
    ) -> np.ndarray:
        state = self._classify(summary.total)
        annotated = frame.copy()

        if state.level > 0:
            self._draw_vehicle_overlay(annotated, detections, state.overlay_alpha)

        self._draw_congestion_bar(annotated, state)
        return annotated

    def _classify(self, total: int) -> CongestionState:
        if total >= self.high_threshold:
            return CongestionState("HIGH", 3, (0, 0, 255), 0.28)
        if total >= self.medium_threshold:
            return CongestionState("MEDIUM", 2, (0, 200, 255), 0.18)
        return CongestionState("LOW", 1, (0, 220, 0), 0.0)

    def _draw_vehicle_overlay(
        self,
        frame: np.ndarray,
        detections: Detections,
        alpha: float,
    ) -> None:
        overlay = frame.copy()
        height, width = frame.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            x1 = max(0, min(width - 1, x1))
            x2 = max(0, min(width - 1, x2))
            y1 = max(0, min(height - 1, y1))
            y2 = max(0, min(height - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)

        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def _draw_congestion_bar(self, frame: np.ndarray, state: CongestionState) -> None:
        x = 20
        label_y = 145
        bar_y = 158
        bar_w = 320
        bar_h = 12
        segment_w = bar_w // 3

        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 120), (370, 185), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(
            frame,
            f"Congestion: {state.label}",
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            state.color,
            2,
            cv2.LINE_AA,
        )

        cv2.rectangle(frame, (x, bar_y), (x + bar_w, bar_y + bar_h), (70, 70, 70), -1)

        segment_colors = [(0, 220, 0), (0, 200, 255), (0, 0, 255)]
        for idx in range(state.level):
            x1 = x + idx * segment_w
            x2 = x + (idx + 1) * segment_w - 3
            if idx == 2:
                x2 = x + bar_w
            cv2.rectangle(
                frame,
                (x1, bar_y),
                (x2, bar_y + bar_h),
                segment_colors[idx],
                -1,
            )

        cv2.rectangle(frame, (x, bar_y), (x + bar_w, bar_y + bar_h), (180, 180, 180), 1)
