from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Detection:
    bbox_xyxy: Tuple[int, int, int, int]
    cls_name: str
    conf: float


@dataclass(frozen=True)
class CountSummary:
    total: int
    by_class: Dict[str, int]


Detections = List[Detection]
