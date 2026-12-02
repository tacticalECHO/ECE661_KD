"""Bias correction for the omitted digit (Hinton et al., 2015, Section 3).

A student trained without digit d never receives a positive label for d, so the output bias of
class d can end up too low. Following Hinton et al., we add a constant delta to that class's
output logit (equivalently, to its bias in the last Linear layer) without any retraining.

Protocol:
  - delta is chosen on the complete validation split (5,000 images, all ten digits), maximizing
    overall validation accuracy; ties go to the smallest delta. This uses validation images of
    the omitted digit, which training and model selection never saw.
  - the test set is evaluated only twice per run: at delta = 0 and at the selected delta.
  - CE students are included as a control: if a pure bias shift also helps them, the gain would
    not come from the teacher's soft targets.

Outputs:
  results/bias_correction.csv         one row per run (selected delta, before/after numbers)
  results/bias_correction_sweep.csv   full-validation metrics for every delta of every run
  figures/bias_correction.pdf / .png
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parents[1]))
os.chdir(EXP_DIR)

from models.mnist import StudentCNN
from prepare_data import build_loaders

SUMMARY_PATH = Path("results/summary.csv")
SEEDS = ("42", "123", "456")
DELTAS = np.round(np.arange(0.0, 80.0 + 1e-9, 0.25), 2)

# (tag, label, summary.csv filter, color)
SETTINGS = [
    ("ce", "CE", {"method": "ce", "T": ""}, "#eb6834"),
    ("kd_T4", "KD, T = 4", {"method": "kd", "T": "4.0"}, "#2a78d6"),
    ("kd_T20", "KD, T = 20", {"method": "kd", "T": "20.0"}, "#2a78d6"),  # same color: both KD
]

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"


def find_runs(digit, criteria):
    with open(SUMMARY_PATH, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["student"] == "StudentCNN" and r["exclude_classes"] == str(digit)
                and all(r[k] == v for k, v in criteria.items())]
    if sorted(r["seed"] for r in rows) != sorted(SEEDS):
        raise ValueError(f"{criteria}: expected seeds {SEEDS}, found {[r['seed'] for r in rows]}")
    return sorted(rows, key=lambda r: SEEDS.index(r["seed"]))


def collect_logits(model, loader, device):
    logits, labels = [], []
    with torch.inference_mode():
        for images, y in loader:
            logits.append(model(images.to(device)).float().cpu())
            labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def metrics(logits, labels, digit, delta):
    shifted = logits.copy()
    shifted[:, digit] += delta
    pred = shifted.argmax(axis=1)
    wrong = pred != labels
    is_digit = labels == digit
    return {
        "errors": int(wrong.sum()),
        "acc": float(1 - wrong.mean()),
        "digit_acc": float(1 - wrong[is_digit].mean()),
        "other_errors": int(wrong[~is_digit].sum()),
        "false_digit": int(((pred == digit) & ~is_digit).sum()),
    }


def select_delta(val_sweep):
    best = max(m["acc"] for m in val_sweep.values())
    return min(d for d, m in val_sweep.items() if m["acc"] == best)


def plot(per_setting, digit):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK_SECONDARY, "xtick.color": INK_SECONDARY,
                         "ytick.color": INK_SECONDARY, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)

    ax = axes[0]
    for label, color, runs in per_setting:
        curves = np.array([[run["val_sweep"][d]["errors"] for d in DELTAS] for run in runs])
        for c in curves:
            ax.plot(DELTAS, c, color=color, linewidth=0.6, alpha=0.3)
        legend_label = {"CE": "CE", "KD, T = 4": "KD (T = 4, 20)"}.get(label)
        ax.plot(DELTAS, curves.mean(axis=0), color=color, linewidth=2, label=legend_label)
        chosen = np.mean([run["delta"] for run in runs])
        ax.axvline(chosen, color=color, linewidth=1, linestyle="--")
    ax.set_xlabel(f"Added logit for digit {digit} (delta)")
    ax.set_ylabel("Full-validation errors (of 5,000)")
    ax.set_title("Choosing delta on the full validation split", loc="left", color=INK, fontsize=10)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1500)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none",
              framealpha=1)

    ax = axes[1]
    x = np.arange(len(per_setting))
    width = 0.36
    for k, (key, name, shade) in enumerate([("before", "delta = 0", 0.35), ("after", "selected delta", 1.0)]):
        for i, (label, color, runs) in enumerate(per_setting):
            vals = np.array([run[key]["digit_acc"] * 100 for run in runs])
            xi = x[i] + (k - 0.5) * width
            ax.bar(xi, vals.mean(), width=width, color=color, alpha=shade, edgecolor="white",
                   linewidth=2)
            ax.errorbar(xi, vals.mean(), yerr=vals.std(ddof=1), color=INK, capsize=3,
                        elinewidth=1, linewidth=0)
            ax.text(xi, vals.mean() + vals.std(ddof=1) + 2, f"{vals.mean():.1f}", ha="center",
                    va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, [label for label, _, _ in per_setting])
    ax.set_ylim(0, 130)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"Test accuracy on digit {digit} (%)")
    ax.set_title("Test set, before and after correction", loc="left", color=INK, fontsize=10)
    ax.legend(handles=[Patch(facecolor=INK_SECONDARY, alpha=0.35, label="delta = 0"),
                       Patch(facecolor=INK_SECONDARY, label="selected delta")],
              loc="upper left", ncol=2)

    Path("figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/bias_correction.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Figure saved to figures/bias_correction.pdf and .png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--digit", type=int, default=1)
    args = parser.parse_args()
    digit = args.digit

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # batch size 128 matches the evaluation in the training scripts, so delta = 0 reproduces
    # summary.csv exactly (other batch sizes can flip a borderline prediction in float32)
    _, full_val_loader, test_loader = build_loaders(batch_size=128, augment=False,
                                                    exclude_classes=None, split_seed=42)

    rows, sweep_rows, per_setting = [], [], []
    for tag, label, criteria, color in SETTINGS:
        runs = []
        for r in find_runs(digit, criteria):
            model = StudentCNN().to(device)
            ckpt = torch.load(f"checkpoints/{r['run_name']}.pt", map_location=device,
                              weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            val_logits, val_labels = collect_logits(model, full_val_loader, device)
            val_sweep = {float(d): metrics(val_logits, val_labels, digit, d) for d in DELTAS}
            delta = select_delta(val_sweep)
            if delta == DELTAS[-1]:
                raise ValueError(f"{r['run_name']}: selected delta is the grid maximum "
                                 f"{DELTAS[-1]}; widen DELTAS")

            test_logits, test_labels = collect_logits(model, test_loader, device)
            before = metrics(test_logits, test_labels, digit, 0.0)
            after = metrics(test_logits, test_labels, digit, delta)
            if before["errors"] != int(r["test_errors"]):
                raise ValueError(f"{r['run_name']}: {before['errors']} test errors at delta 0, "
                                 f"summary.csv says {r['test_errors']}")

            runs.append({"delta": delta, "val_sweep": val_sweep, "before": before, "after": after})
            for d, m in val_sweep.items():
                sweep_rows.append({"run_name": r["run_name"], "setting": tag, "seed": r["seed"],
                                   "delta": d, **{f"val_{k}": v for k, v in m.items()}})
            row = {"run_name": r["run_name"], "setting": tag, "seed": r["seed"], "digit": digit,
                   "selected_delta": delta,
                   "val_acc_before": val_sweep[0.0]["acc"], "val_acc_after": val_sweep[delta]["acc"]}
            for when, m in (("before", before), ("after", after)):
                row.update({f"test_{k}_{when}": v for k, v in m.items()})
            rows.append(row)
            print(f"{label:11s} seed {r['seed']:>3s}: delta {delta:5.2f} | test errors "
                  f"{before['errors']:4d} -> {after['errors']:4d} | digit {digit} "
                  f"{before['digit_acc'] * 100:5.1f}% -> {after['digit_acc'] * 100:5.1f}% | other errors "
                  f"{before['other_errors']:3d} -> {after['other_errors']:3d} | false {digit}s "
                  f"{before['false_digit']} -> {after['false_digit']}")
        per_setting.append((label, color, runs))

    for path, data in (("results/bias_correction.csv", rows),
                       ("results/bias_correction_sweep.csv", sweep_rows)):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)
        print("Saved", path)

    plot(per_setting, digit)


if __name__ == "__main__":
    main()
