"""Summarize uncertainty scores and compare review queues at fixed review budgets."""
from pathlib import Path
import argparse
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="outputs/emi_od_results.csv")
    p.add_argument("--out", default="outputs/experiment_summary.csv")
    args = p.parse_args()
    df = pd.read_csv(args.csv)
    if df.empty:
        raise SystemExit("No detections in results CSV.")
    rows = []
    n = len(df)
    for fraction in (0.05, 0.10, 0.20, 0.30):
        k = max(1, round(n*fraction))
        for score_name, score in [
            ("confidence_lowest", -df["confidence"]),
            ("entropy_highest", df["predictive_entropy_bits"]),
            ("ensemble_disagreement_highest", df["mi_disagreement_proxy_bits"])
        ]:
            chosen = df.loc[score.nlargest(k).index]
            rows.append({
                "review_budget_fraction": fraction,
                "ranking": score_name,
                "detections_flagged": k,
                "mean_confidence_flagged": chosen["confidence"].mean(),
                "mean_entropy_flagged": chosen["predictive_entropy_bits"].mean(),
                "mean_disagreement_flagged": chosen["mi_disagreement_proxy_bits"].mean(),
                "flip_match_rate_flagged": chosen["flip_match"].astype(float).mean()
            })
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    print(f"\nSaved: {args.out}")
    print("These are review-queue diagnostics, not precision/recall/mAP.")
if __name__ == "__main__":
    main()
