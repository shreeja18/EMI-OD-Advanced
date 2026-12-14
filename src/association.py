"""IoU-based cross-model and cross-view association."""
import numpy as np

def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    aa = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    ab = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return inter / (aa + ab - inter + 1e-9)

def best_match(reference, candidates, threshold=0.5, class_agnostic=True):
    best, best_iou = None, 0.0
    for candidate in candidates:
        if not class_agnostic and candidate["class_id"] != reference["class_id"]:
            continue
        score = box_iou(reference["box"], candidate["box"])
        if score > best_iou:
            best, best_iou = candidate, score
    return (best, best_iou) if best is not None and best_iou >= threshold else (None, best_iou)
