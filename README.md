# When Does the Teacher Help? Temperature, Missing Classes, Reverse and Decoupled Knowledge Distillation

Code, results and poster for our ECE 661 (Duke University, Fall 2026) Project 6 on knowledge
distillation (KD), by Wenhao Wu, Lewei Jiang and Ziheng Pan.

We study when a teacher's soft targets help a student, in three experiments:

| | Data | Teacher → student | Question | Directory |
|---|---|---|---|---|
| A | MNIST | CNN (1.68M) → CNN (52k) | Temperature, a class missing from the transfer set, logit bias calibration, student capacity, dropout | [`experiments/expA`](experiments/expA) |
| B | CIFAR-10 | ResNet-34 (21.3M) → ResNet-50 (23.5M) | Reverse KD from a comparable, smaller teacher, with a label-smoothing control | [`experiments/expB`](experiments/expB) |
| C | CIFAR-100 | ResNet32x4 (7.43M) → ResNet8x4 (1.23M) | Target-class (TCKD) vs. non-target-class (NCKD) knowledge and decoupled KD (DKD) | [`experiments/expC`](experiments/expC) |

Each experiment directory has its own README with the models, data protocol, training settings,
commands to reproduce the runs, output files and a results summary.

## Main results

Test accuracy on the official 10,000-image test sets; students are mean ± sample SD over seeds 42,
123 and 456.

- **A (MNIST).** KD at T = 4 reduces test errors from 123 ± 15 (CE) to 84 ± 7. With digit 1 removed
  from the transfer set, CE never predicts it, while KD recognizes 69.8 ± 12.3% of the test
  images of digit 1 from soft targets alone; a logit bias chosen on the full validation set raises
  this to 97.6%.
- **B (CIFAR-10).** The teacher and the CE student are comparable (test 95.18% vs. 95.61%).
  Reverse KD (95.51 ± 0.07%) and label smoothing (95.32 ± 0.19%) do not improve on CE
  (95.61 ± 0.07%).
- **C (CIFAR-100).** CE 71.78%, KD 72.91%, TCKD 68.31%, NCKD 74.38%, DKD 75.12% (the DKD paper
  reports 76.32%). Non-target knowledge gives most of the gain under our loss weights.

## Repository layout

```
.
├── models/
│   ├── mnist.py            # CNN teacher and students for Experiment A (incl. dropout variants)
│   ├── cifar10_resnet.py   # torchvision ResNet-34/50 with a CIFAR stem (Experiment B)
│   └── cifar_resnet.py     # ResNet8x4 / ResNet32x4 (Experiment C)
├── losses.py               # classical KD, TCKD, NCKD and DKD losses
├── utils.py                # per-class evaluation and summary-table helpers
├── experiments/
│   ├── expA/               # MNIST: scripts, results/ (CSV logs and summaries), figures/
│   ├── expB/               # CIFAR-10: scripts, results/, figures/
│   └── expC/               # CIFAR-100: scripts, results/, figures/
├── poster/                 # poster (PDF, PPTX, PNG)
└── LICENSE
```

Every experiment script adds the repository root to `sys.path` and changes into its own
experiment directory, so it can be started from anywhere. Datasets are downloaded by torchvision
into `data/`. Checkpoints (`*.pt`), datasets and console logs are not committed; the per-epoch
logs, summary tables and figures are.

## Environment

Python 3.11–3.12 with PyTorch and torchvision, a CUDA GPU (the scripts use `cuda`), and numpy
and matplotlib for the analysis and plotting scripts (pandas for
`experiments/expA/missing_confusion.py`). The exact versions used for each
experiment are listed in its README; they differ between experiments because the three
experiments were run on different machines.

## Evaluation protocol

For every dataset, 5,000 images of the official training set are held out as a validation set
(split seed 42). Each run keeps the checkpoint with the best validation accuracy, and the official
test set is evaluated once on that checkpoint; it is not used for model selection or tuning.
Teachers are trained once (seed 42); students use seeds 42, 123 and 456, and methods are compared
in pairs with the same seed.

## License

MIT, see [LICENSE](LICENSE).
