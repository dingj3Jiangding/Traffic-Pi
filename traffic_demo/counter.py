from collections import Counter

from .types import CountSummary, Detections


class TrafficCounter:
    def count(self, detections: Detections) -> CountSummary:
        by_class = dict(Counter(det.cls_name for det in detections))
        total = sum(by_class.values())
        return CountSummary(total=total, by_class=by_class)
