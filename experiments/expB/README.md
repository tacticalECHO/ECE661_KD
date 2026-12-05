# Experiment B: Reverse Knowledge Distillation on CIFAR-10

This directory contains the code and raw results for Experiment B of our ECE 661 Project 6
(knowledge distillation). It tests *reverse* distillation on CIFAR-10: a ResNet-50 student
(23.5M parameters) is distilled from a ResNet-34 teacher (21.3M parameters) that is not more
accurate than the student trained on labels alone. It covers:

- the ResNet-34 teacher and the ResNet-50 student, with parameter counts and FLOPs;
- the student trained on ground-truth labels (CE) and with classical KD (Hinton et al., 2015),
  three seeds each, compared on the test set and paired by seed;
- a temperature check (T = 2, 4, 8) on the validation split;
- a label-smoothing control, suggested in the proposal feedback, to separate the effect of the
  teacher's soft targets from generic output regularization.

Shared code lives at the repository root and is not duplicated here:

| Path (repo root) | Contents |
|---|---|
| `models/cifar10_resnet.py` | `build_model`: torchvision ResNet-34/50 with a CIFAR stem |
| `losses.py` | `kd_loss`, the classical KD loss |
| `utils.py` | `evaluate_per_class` (loss, accuracy, error count, per-class accuracy) |
| `data/` | CIFAR-10, downloaded by torchvision on first use |

## Layout

```
experiments/expB/
├── prepare_data.py        # CIFAR-10 loaders, fixed train/val split, augmentation
├── train_teacher.py       # ResNet-34 teacher (CE)
├── train_student_ce.py    # ResNet-50 student on ground-truth labels
├── train_student_kd.py    # ResNet-50 student with classical KD from the teacher
├── train_student_ls.py    # ResNet-50 student with label smoothing (control)
├── evaluate.py            # validation loop used during training; single-checkpoint evaluation
├── evaluate_final.py      # one test-set evaluation of the teacher and all CE/KD students
├── evaluate_ls.py         # test-set evaluation of the label-smoothing students, paired with CE/KD
├── FLOPs.py               # parameter and FLOP counts -> results/model_stats.csv
├── plot_results.py        # figures/*.pdf and *.png from the result files
├── configs/               # JSON records of the training settings
├── splits/                # cifar10_seed42.json: train/val indices and normalization statistics
├── results/               # per-epoch logs, run records and summary tables
└── figures/               # generated figures
```

Each script adds the repository root to `sys.path` and changes the working directory to
`experiments/expB`, so it can be launched from any directory and every relative path
(`results/`, `checkpoints/`, `splits/`) resolves inside `experiments/expB`. Checkpoints
(`checkpoints/*.pt`) and logs (`logs/`) are not committed.

## Environment

- CE, KD and teacher runs: Python 3, PyTorch 2.8.0 (CUDA 12.6), torchvision 0.23.0, as recorded in
  `results/*.json`.
- Label-smoothing runs: PyTorch 2.11.0 (CUDA 12.8) on an RTX 5090 Laptop GPU.
- A CUDA GPU is required, because the device is hard-coded to `cuda`.

## Models

Both networks are the torchvision implementations (`weights=None`, 10 outputs) with the usual
CIFAR stem: the first layer is a 3×3 convolution with stride 1 and the initial max-pooling is
removed, so the first residual stage works at 32×32.

| Role | Model | Block | Params | MACs | FLOPs |
|---|---|---|---|---|---|
| Teacher | ResNet-34 | basic, [3, 4, 6, 3] | 21,282,122 | 1.159 G | 2.319 G |
| Student | ResNet-50 | bottleneck, [3, 4, 6, 3] | 23,520,842 | 1.298 G | 2.596 G |

FLOPs are counted as 2 × MACs over Conv2d and Linear layers only (`FLOPs.py`,
`results/model_stats.csv`). The student is about 10% larger than the teacher.

## Data and evaluation protocol

- The 50,000 CIFAR-10 training images are split once into 45,000 training and 5,000 validation
  images (`split_seed = 42`). The indices and the per-channel normalization statistics, computed
  on the 45,000 training images only, are stored in `splits/cifar10_seed42.json` and reused by
  every run.
- Training augmentation: random 32×32 crop with 4-pixel padding and horizontal flip, driven by a
  seeded generator. Validation and test images are only normalized.
- Every run keeps the checkpoint with the best validation accuracy. The temperature was chosen on
  validation data; the other settings were fixed in advance. Nothing was tuned on the test set.
- The 10,000-image test set is evaluated once per final checkpoint by `evaluate_final.py`
  (CE, KD, teacher) or `evaluate_ls.py` (label smoothing).
- Students use seeds 42, 123 and 456. The seed sets the initialization, data order and
  augmentation; the split is the same for all runs. KD and CE runs with the same seed are
  compared as pairs.

## Training settings

All networks (teacher and students) use the same recipe:

| Setting | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, weight decay 5e-4 |
| Learning rate | 0.1, linear warmup over 10 epochs, then cosine decay to 0 (stepped per update) |
| Epochs | 200 |
| Batch size | 128 |
| Determinism | `cudnn.deterministic = True`, `cudnn.benchmark = False`, `num_workers = 0` |

The KD loss (`losses.py`) is

    L = (1 − α) · CE(student, y) + α · T² · KL(softmax(t/T) ‖ softmax(s/T))

with α = 0.9 and T = 4. The teacher is frozen in eval mode and its logits are detached. The
label-smoothing control replaces CE with `CrossEntropyLoss(label_smoothing=0.1)` and changes
nothing else; its validation loss is still plain CE.

## Reproducing the results

The CE, KD and teacher scripts are configured by constants at the top of each file (`SEED`,
`TEMPERATURE`, `TEACHER`, ...); edit them before each run. From the repository root:

```bash
# 1. teacher (seed 42)
python experiments/expB/train_teacher.py

# 2. students: set SEED in each script to 42, 123 and 456 in turn
python experiments/expB/train_student_ce.py
python experiments/expB/train_student_kd.py        # TEMPERATURE = 4.0, ALPHA = 0.9

# 3. temperature check (seed 42 only, validation only): TEMPERATURE = 2.0 and 8.0
python experiments/expB/train_student_kd.py

# 4. one test-set evaluation of the teacher and the CE/KD students
python experiments/expB/evaluate_final.py

# 5. parameter/FLOP counts and figures
python experiments/expB/FLOPs.py
python experiments/expB/plot_results.py

# 6. label-smoothing control
python experiments/expB/train_student_ls.py --seed 42  --label-smoothing 0.1
python experiments/expB/train_student_ls.py --seed 123 --label-smoothing 0.1
python experiments/expB/train_student_ls.py --seed 456 --label-smoothing 0.1
python experiments/expB/evaluate_ls.py --label-smoothing 0.1
```

One run takes about 6 hours on the GPU used for the original runs (about 107 s per epoch) and
about 2 hours on an RTX 5090 Laptop GPU; three runs in parallel on the latter take about 5.5 hours.
See the notes below about the teacher checkpoint name and the evaluation output directory.

## Output files

| File | Contents |
|---|---|
| `results/<run>.csv` | Per-epoch training and validation loss/accuracy for one run |
| `results/<run>.json` | Run record: full configuration, software versions, best epoch |
| `results/summary.csv` | One row per run: configuration, best epoch, best validation accuracy |
| `results/final_evaluation/summary.csv` | Test results of the teacher and the six CE/KD students, with per-class accuracy |
| `results/final_evaluation/aggregate.json` | Means, sample SDs and the paired KD − CE differences |
| `results/final_evaluation/protocol.json` | Checkpoints (with SHA-256) used for the test evaluation |
| `results/model_stats.csv` | Parameter, MAC and FLOP counts |
| `results/label_smoothing/` | Label-smoothing test results and paired differences (written by `evaluate_ls.py`) |

## Figures

| Figure | Shows |
|---|---|
| `training_curves` | Validation loss (log scale) and accuracy over 200 epochs, CE vs KD; thin lines are seeds, thick lines means |
| `late_training_curves` | The same curves for epochs 151–200, where the checkpoints are selected |
| `temperature_validation` | Best validation accuracy of KD at T = 2, 4, 8 against CE (seed 42) |
| `test_comparison` | Test accuracy per seed with mean ± SD, and the paired KD − CE differences |
| `model_size` | Parameters and FLOPs of teacher and student |

## Results summary

Test accuracy on the 10,000 CIFAR-10 test images (best-validation checkpoints):

| Model | Seed | Best epoch | Val. acc. | Test acc. | Test errors |
|---|---|---|---|---|---|
| Teacher ResNet-34 | 42 | 196 | 96.24% | 95.18% | 482 |
| CE ResNet-50 | 42 | 186 | 96.10% | 95.68% | 432 |
| CE ResNet-50 | 123 | 189 | 96.14% | 95.54% | 446 |
| CE ResNet-50 | 456 | 189 | 95.80% | 95.60% | 440 |
| KD ResNet-50 (T = 4) | 42 | 185 | 95.98% | 95.44% | 456 |
| KD ResNet-50 (T = 4) | 123 | 197 | 96.02% | 95.52% | 448 |
| KD ResNet-50 (T = 4) | 456 | 185 | 95.92% | 95.58% | 442 |
| LS ResNet-50 (ε = 0.1) | 42 | 190 | 95.94% | 95.21% | 479 |
| LS ResNet-50 (ε = 0.1) | 123 | 197 | 95.72% | 95.54% | 446 |
| LS ResNet-50 (ε = 0.1) | 456 | 185 | 95.78% | 95.21% | 479 |

| Method | Test acc. (mean ± sample SD, 3 seeds) |
|---|---|
| CE | 95.61 ± 0.07% |
| KD, T = 4 | 95.51 ± 0.07% |
| Label smoothing, ε = 0.1 | 95.32 ± 0.19% |
| KD − CE, paired by seed | −0.09 ± 0.13 pp (−0.24, −0.02, −0.02) |
| LS − CE, paired by seed | −0.29 ± 0.25 pp (−0.47, 0.00, −0.39) |
| KD − LS, paired by seed | +0.19 ± 0.20 pp (+0.23, −0.02, +0.37) |

Temperature check (seed 42, best validation accuracy): T = 2: 95.84%, T = 4: 95.98%,
T = 8: 95.86%, against 96.10% for CE. T = 4 was kept for the three-seed comparison.

Reverse KD gives no measurable gain: every KD run is at or slightly below the CE run with the
same seed, and the mean difference is within one SD of zero. The teacher and the CE student are
comparable: the teacher is 0.23 pp higher on validation but 0.43 pp lower on test, and with one
teacher seed neither difference is reliable.

Label smoothing does not help either. Its mean validation accuracy (95.81%) and test accuracy
(95.32%) are the lowest of the three students, it is below or equal to CE for every seed, and KD
is at or above it for two of the three seeds. None of these paired differences is clearly larger
than the seed-to-seed variation. With this recipe (weight decay, augmentation, 200 epochs) neither
the teacher's soft targets nor uniform smoothing adds anything measurable over the hard labels,
so the control cannot tell whether the teacher carries information beyond regularization. It
only indicates that, at ε = 0.1, extra output regularization does not help this student. The LS pairing
is also looser than the KD/CE pairing (see the cross-machine note below).

## Notes and limitations

- **One teacher seed.** The teacher's seed-to-seed variation is unknown, and its validation/test
  gap (96.24% vs 95.18%) is larger than the students'. We therefore describe the teacher as
  comparable to the student, not weaker.
- **Temperature check.** T = 2 and T = 8 were run for seed 42 only and evaluated on validation
  only; they are not part of the test comparison.
- **Teacher checkpoint name.** `train_teacher.py` saves `checkpoints/teacher_resnet34_seed42.pt`,
  while `train_student_kd.py` and `evaluate_final.py` refer to the original run's file
  `checkpoints/teacher_resnet34_s42_aa89a5a55c45d775.pt`. When retraining, rename the checkpoint
  or edit the `TEACHER` / `TEACHER_CHECKPOINT` constants.
- **Evaluation output directory.** `evaluate_final.py` writes to `results/evaluation/`, while the
  committed test results and `plot_results.py` use `results/final_evaluation/`. Move the files
  (or change `OUTPUT_DIR`) before plotting.
- **Log format.** The committed per-epoch logs come from the original training pipeline and also
  record timing and memory columns. The current scripts write only epoch, losses and accuracies;
  `plot_results.py` reads only those shared columns.
- **Absolute paths.** `results/summary.csv` and the files in `results/final_evaluation/` contain
  absolute checkpoint paths from the machine the runs were made on. They are records only and are
  not read by any script.
- **Cross-machine pairing.** The label-smoothing runs were trained on a different GPU and PyTorch
  version than the CE and KD runs. The seed still fixes the data order and augmentation, but GPU
  arithmetic differs, so the training trajectories are not identical and the seed pairing with
  CE/KD is looser than the CE/KD pairing itself.
- **Scope.** Teacher and student differ in depth, block type and size at the same time, and the
  student is larger than the teacher. The result shows that this particular teacher does not
  help this student; it does not isolate which of these factors matters.
