from typing import List, Optional, Set

import numpy as np
from ultralytics import YOLO

from .types import Detection


class Detector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.25,
        imgsz: int = 640,
        vehicle_classes: Optional[Set[str]] = None,
    ) -> None:
        self.vehicle_classes = vehicle_classes or {
            "car",
            "bus",
            "truck",
            "motorcycle",
            "bicycle",
        }
        self.conf = conf
        self.imgsz = imgsz

        try:
            self.model = YOLO(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model '{model_path}'. "
                "Make sure ultralytics is installed and the model path is valid."
            ) from exc

    def infer(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        result = results[0]

        detections: List[Detection] = []
        boxes = result.boxes
        names = result.names

        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()

        for idx in range(len(xyxy)):
            class_name = names[int(cls[idx])]
            if class_name not in self.vehicle_classes:
                continue

            x1, y1, x2, y2 = xyxy[idx]
            detections.append(
                Detection(
                    bbox_xyxy=(int(x1), int(y1), int(x2), int(y2)),
                    cls_name=class_name,
                    conf=float(conf[idx]),
                )
            )
        return detections
