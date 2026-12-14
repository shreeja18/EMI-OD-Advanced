"""Multi-model sports object detection and uncertainty annotation."""
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from .association import best_match
from .metrics import confidence_background_proxy, predictive_entropy, ensemble_disagreement, uncertainty_label

def extract_detections(result):
    out = []
    if result.boxes is None:
        return out
    for b in result.boxes:
        out.append({
            "box": b.xyxy[0].cpu().numpy().astype(float),
            "confidence": float(b.conf[0].item()),
            "class_id": int(b.cls[0].item())
        })
    return out

class SportsEMIOD:
    def __init__(self, weights, conf=0.20, nms_iou=0.50, match_iou=0.45, device="cpu"):
        if not weights:
            raise ValueError("Provide at least one model checkpoint.")
        self.models = [YOLO(w) for w in weights]
        self.weights = list(weights)
        self.conf, self.nms_iou = conf, nms_iou
        self.match_iou, self.device = match_iou, device
        self.names = self.models[0].names
        self.num_classes = len(self.names)

    def _predict_one(self, model, image):
        result = model.predict(image, conf=self.conf, iou=self.nms_iou,
                               device=self.device, verbose=False)[0]
        return extract_detections(result)

    def predict(self, image):
        if image is None:
            raise ValueError("Image is empty or unreadable.")
        model_dets = [self._predict_one(m, image) for m in self.models]
        flip = cv2.flip(image, 1)
        h, w = image.shape[:2]
        flip_dets = self._predict_one(self.models[0], flip)
        for d in flip_dets:
            x1, y1, x2, y2 = d["box"]
            d["box"] = np.array([w-x2, y1, w-x1, y2], dtype=float)

        # Reference detections come from model 0. Other members are spatially matched
        # regardless of class so class disagreement is visible in the category proxy.
        enriched = []
        for ref in model_dets[0]:
            member_probs = []
            matched_models = 0
            for detections in model_dets:
                match, _ = best_match(ref, detections, self.match_iou, class_agnostic=True)
                if match is None:
                    p = np.zeros(self.num_classes + 1)
                    p[-1] = 1.0
                else:
                    matched_models += 1
                    p = confidence_background_proxy(match["class_id"], match["confidence"], self.num_classes)
                member_probs.append(p)

            # Flip consistency for reference detection.
            flip_match, flip_iou = best_match(ref, flip_dets, self.match_iou, class_agnostic=False)
            probs = np.asarray(member_probs)
            ent = predictive_entropy(probs)
            disagreement = ensemble_disagreement(probs)
            enriched.append({
                **ref,
                "entropy": ent,
                "mi_disagreement_proxy": disagreement,
                "uncertainty": uncertainty_label(ent, disagreement),
                "ensemble_support": matched_models,
                "ensemble_size": len(self.models),
                "flip_match": flip_match is not None,
                "flip_iou": float(flip_iou),
                "flip_confidence": float(flip_match["confidence"]) if flip_match else 0.0
            })
        return enriched

    def annotate(self, image, detections):
        out = image.copy()
        colors = {"LOW": (40, 180, 40), "MEDIUM": (0, 165, 255), "HIGH": (0, 0, 230)}
        for d in detections:
            x1, y1, x2, y2 = d["box"].astype(int)
            cls_name = self.names.get(d["class_id"], str(d["class_id"]))
            label = (f"{cls_name} {d['confidence']:.2f} | "
                     f"H={d['entropy']:.2f} D={d['mi_disagreement_proxy']:.2f} "
                     f"{d['uncertainty']}")
            color = colors[d["uncertainty"]]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, label, (x1, max(18, y1-7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        return out
