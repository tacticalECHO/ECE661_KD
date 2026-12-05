# Label-smoothing control for Experiment B.
# Identical to train_student_ce.py (same model, data split, augmentation, optimizer, warmup + cosine
# schedule and checkpoint selection) except that the training loss is cross-entropy with label
# smoothing. Validation loss is still plain cross-entropy, so it stays comparable with the CE and
# KD logs; the checkpoint is chosen on validation accuracy as before.
#
#   python train_student_ls.py --seed 42 --label-smoothing 0.1
import argparse
import csv
import math
import os
import random
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parents[1]))
os.chdir(EXP_DIR)

import numpy as np
import torch
import torch.nn as nn

from models.cifar10_resnet import build_model
from prepare_data import build_loaders
from evaluate import evaluate

SPLIT_SEED = 42
EPOCHS = 200
SCHEDULE_EPOCHS = 200
BATCH_SIZE = 128
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 10
MIN_LR = 0.0
DEVICE = "cuda"
AUGMENT = True
STUDENT = "resnet50"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="for smoke tests only; the schedule always spans SCHEDULE_EPOCHS")
    parser.add_argument("--run-suffix", default="", help="appended to the run name (smoke tests)")
    return parser.parse_args()


def main():
    args = parse_args()
    seed, smoothing = args.seed, args.label_smoothing
    tag = f"{smoothing:g}".replace(".", "p")
    run_name = f"student_ls{tag}_{STUDENT}_seed{seed}{args.run_suffix}"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(DEVICE)

    train_loader, val_loader, _ = build_loaders(
        batch_size=BATCH_SIZE, seed=seed, augment=AUGMENT, split_seed=SPLIT_SEED, download=False
    )

    model = build_model(STUDENT).to(device)
    train_criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM,
                                weight_decay=WEIGHT_DECAY)
    steps_per_epoch = len(train_loader)
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch
    total_steps = SCHEDULE_EPOCHS * steps_per_epoch

    # same per-update warmup and cosine schedule as the CE and KD runs
    def learning_rate_multiplier(update):
        if update < warmup_steps:
            return (update + 1) / warmup_steps
        progress = min(1.0, (update - warmup_steps) / (total_steps - warmup_steps))
        minimum = MIN_LR / LR
        return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=learning_rate_multiplier)
    checkpoint_path = Path("checkpoints") / f"{run_name}.pt"
    log_path = Path("results") / f"{run_name}.csv"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0

    print("Training CIFAR-10 student with label smoothing")
    print(f"Run: {run_name} | seed {seed} | label smoothing {smoothing} | epochs {args.epochs}",
          flush=True)

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

        for epoch in range(args.epochs):
            model.train()
            total_loss, correct, total = 0.0, 0, 0
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(images)
                loss = train_criterion(logits, labels)
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, batch {batch_idx + 1}")
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += loss.item() * labels.size(0)
                correct += (logits.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)

            train_loss, train_acc = total_loss / total, correct / total
            val_loss, val_acc = evaluate(model, val_loader, val_criterion, device)
            print(f"Epoch {epoch + 1:03d}/{args.epochs} | Train Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc * 100:.2f}% | Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc * 100:.2f}%", flush=True)
            writer.writerow([epoch + 1, train_loss, train_acc, val_loss, val_acc])
            f.flush()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({"model_state_dict": model.state_dict(), "run_name": run_name,
                            "epoch": epoch + 1, "val_acc": val_acc, "seed": seed,
                            "split_seed": SPLIT_SEED, "batch_size": BATCH_SIZE,
                            "model_name": STUDENT, "label_smoothing": smoothing},
                           checkpoint_path)
                print(f"Saved best checkpoint: {best_val_acc * 100:.2f}%", flush=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    print("Run:", run_name)
    print("Checkpoint:", checkpoint_path)
    print("Best epoch:", checkpoint["epoch"])
    print(f"Best validation accuracy: {100 * checkpoint['val_acc']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
