from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

@dataclass
class Detection:
    cls_name: str
    conf: float
    box: Tuple[int, int, int, int]
    roi_severity: Optional[str] = None

DEFAULT_CONFIG = {
    "weights": {
        "dusty": 0.5,
        "bird_mild": 1.0,
        "bird_severe": 2.0,
        "physical_mild": 2.5,
        "physical_severe": 4.0,
        "electrical_mild": 3.5,
        "electrical_severe": 5.0,
        "non_defective": 0.0
    },
    "base_penalty": {
        "electrical_severe": 30,
        "physical_severe": 20,
        "bird_severe": 15
    }
}


def score_image(detections: List[Detection], img_shape, config=DEFAULT_CONFIG):
    H, W = img_shape[:2]
    panel_area = H * W
    total_impact = 0.0
    defect_summary: Dict[str, int] = {}

    for det in detections:
        cls = det.cls_name
        if cls == "non_defective":
            continue  # skip healthy detections

        x1, y1, x2, y2 = det.box
        defect_area = max(1, (x2 - x1) * (y2 - y1))
        area_ratio = defect_area / panel_area
        weight = config["weights"].get(cls, 1.0)

        impact = weight * area_ratio * 100

        # enforce a minimum penalty for severe defects
        base_penalty = config["base_penalty"].get(cls, 0)
        impact = max(impact, base_penalty)

        total_impact += impact
        defect_summary[cls] = defect_summary.get(cls, 0) + 1

    score = max(0, 100 - total_impact)
    score = round(score, 2)

    if score >= 90:
        condition = "Good"
    elif score >= 75:
        condition = "Degraded"
    else:
        condition = "Critical"

    return score, condition, defect_summary
