import argparse
from pathlib import Path
import cv2
import pandas as pd
from src.inference import SportsEMIOD

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Image file or folder")
    ap.add_argument("--weights", nargs="+", default=["yolov8n.pt"])
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--match-iou", type=float, default=0.45)
    ap.add_argument("--device", default="cpu", help="cpu, 0, etc.")
    ap.add_argument("--output", default="outputs")
    args = ap.parse_args()

    src = Path(args.source)
    images = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    if not images:
        raise SystemExit(f"No supported images found in {src}")
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    detector = SportsEMIOD(args.weights, args.conf, args.iou, args.match_iou, args.device)
    rows = []
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipping unreadable file: {path}")
            continue
        detections = detector.predict(image)
        cv2.imwrite(str(outdir / f"emi_{path.stem}.jpg"), detector.annotate(image, detections))
        for i, d in enumerate(detections):
            rows.append({
                "image": path.name, "detection_id": i,
                "class_id": d["class_id"],
                "class_name": detector.names.get(d["class_id"], str(d["class_id"])),
                "confidence": d["confidence"], "predictive_entropy_bits": d["entropy"],
                "mi_disagreement_proxy_bits": d["mi_disagreement_proxy"],
                "uncertainty": d["uncertainty"],
                "ensemble_support": d["ensemble_support"],
                "ensemble_size": d["ensemble_size"],
                "flip_match": d["flip_match"], "flip_iou": d["flip_iou"],
                "x1": d["box"][0], "y1": d["box"][1], "x2": d["box"][2], "y2": d["box"][3]
            })
        print(f"{path.name}: {len(detections)} reference detections")
    pd.DataFrame(rows).to_csv(outdir / "emi_od_results.csv", index=False)
    print(f"Saved outputs in {outdir.resolve()}")

if __name__ == "__main__":
    main()
