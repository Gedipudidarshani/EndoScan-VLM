"""
Evaluate saved predictions on the held-out TEST patients only.

    python scripts/evaluate.py --predictions preds.csv --out results/metrics.json

preds.csv columns: patient_id, label (0/1), prob (P(endometriosis)), split (train|val|test).
Refuses to run if any patient appears in more than one split.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluation import PatientLeakageError, evaluate_predictions  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true", help="also write a reliability plot next to --out")
    args = ap.parse_args()

    try:
        report = evaluate_predictions(pd.read_csv(args.predictions), n_boot=args.n_boot, seed=args.seed)
    except PatientLeakageError as exc:
        print(f"REFUSING TO EVALUATE: patient leakage between splits. {exc}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bins = report["reliability_bins"]
        plt.figure(figsize=(4, 4))
        plt.plot([0, 1], [0, 1], "k--", label="perfect")
        plt.plot([b["mean_prob"] for b in bins], [b["observed_rate"] for b in bins], "o-", label="model")
        plt.xlabel("predicted probability")
        plt.ylabel("observed rate")
        plt.title(f"Reliability (ECE={report['ece']:.3f}, n={report['n_patients']} patients)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out.with_name("reliability.png"), dpi=150)
    flag = "  [UNDERPOWERED: <20 patients in a class]" if report["underpowered"] else ""
    print(f"{report['n_patients']} test patients ({report['n_positive']} pos / {report['n_negative']} neg){flag}")
    for k, v in report["metrics"].items():
        ci = report["ci95_patient_bootstrap"][k]
        print(f"  {k:12s} {v if v is None else round(v, 3)}   95% CI {ci}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
