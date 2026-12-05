# Test-set evaluation of the label-smoothing control (train_student_ls.py).
# The CE and KD test results are read from results/final_evaluation/summary.csv (produced by
# evaluate_final.py), so their checkpoints are not needed here. The test set is evaluated once per
# label-smoothing checkpoint, which was selected on validation accuracy during training.
#
#   python evaluate_ls.py --label-smoothing 0.1
import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parents[1]))
os.chdir(EXP_DIR)

from evaluate import evaluate_checkpoint

SEEDS = (42, 123, 456)
DEVICE = "cuda"
BASELINE_SUMMARY = Path("results/final_evaluation/summary.csv")
OUTPUT_DIR = Path("results/label_smoothing")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    args = parser.parse_args()
    tag = f"{args.label_smoothing:g}".replace(".", "p")

    with BASELINE_SUMMARY.open(newline="", encoding="utf-8") as stream:
        baseline = {(row["method"], int(row["seed"])): float(row["test_acc"])
                    for row in csv.DictReader(stream)}

    rows = []
    for seed in SEEDS:
        checkpoint = Path("checkpoints") / f"student_ls{tag}_resnet50_seed{seed}.pt"
        print(f"Evaluating {checkpoint}", flush=True)
        result = evaluate_checkpoint(checkpoint, DEVICE, "test")
        metrics = result["metrics"]
        row = {"run_name": result["run_name"], "method": "ls", "label_smoothing": args.label_smoothing,
               "seed": seed, "best_epoch": result["best_epoch"], "best_val_acc": result["best_val_acc"],
               "test_acc": metrics["acc"], "test_errors": metrics["errors"],
               "test_loss": metrics["loss"], "n": metrics["n"],
               "ce_test_acc": baseline[("ce", seed)], "kd_test_acc": baseline[("kd", seed)]}
        row.update({f"acc_{i}": value for i, value in enumerate(metrics["per_class_acc"])})
        rows.append(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / f"summary_ls{tag}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def pp(values):
        return {"mean_pp": statistics.mean(values), "sample_std_pp": statistics.stdev(values)}

    ls = [100 * r["test_acc"] for r in rows]
    aggregate = {
        "label_smoothing": args.label_smoothing,
        "seeds": list(SEEDS),
        "ls_test_acc_percent": pp(ls),
        "ls_minus_ce_pp": pp([100 * (r["test_acc"] - r["ce_test_acc"]) for r in rows]),
        "kd_minus_ls_pp": pp([100 * (r["kd_test_acc"] - r["test_acc"]) for r in rows]),
        "paired": [{"seed": r["seed"], "ls": 100 * r["test_acc"], "ce": 100 * r["ce_test_acc"],
                    "kd": 100 * r["kd_test_acc"]} for r in rows],
    }
    (OUTPUT_DIR / f"aggregate_ls{tag}.json").write_text(json.dumps(aggregate, indent=2) + "\n",
                                                        encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
