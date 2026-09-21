"""Training loop. Run as: python -m src.train --fold 0"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config, data, metrics
from .dataset import KneeStudyDataset, compute_pos_weight
from .model import KneeMRIModel, build_loss


def set_seed(seed: int = config.SEED) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimiser, device, train: bool):
    model.train() if train else model.eval()
    losses, all_logits, all_targets = [], [], []

    with torch.set_grad_enabled(train):
        for volume, targets, _ in loader:
            volume = volume.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits, _ = model(volume)
            loss = criterion(logits, targets)

            if train:
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

            losses.append(loss.item())
            all_logits.append(logits.detach().float().cpu())
            all_targets.append(targets.detach().float().cpu())

    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    return float(np.mean(losses)), torch.sigmoid(torch.from_numpy(logits)).numpy(), targets


def train_fold(
    fold: int,
    epochs: int,
    output_dir: Path,
    volume_loader=None,
    frame=None,
    **overrides,
) -> float:
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if frame is None:
        frame = data.load_train_table()
    labels = config.resolve_labels(frame)
    if "fold" not in frame.columns:
        frame = data.assign_folds(frame, labels)

    train_frame = frame[frame["fold"] != fold]
    valid_frame = frame[frame["fold"] == fold]
    print(f"fold {fold}: {len(train_frame)} train / {len(valid_frame)} valid studies")

    n_slices = overrides.get("n_slices", config.SLICES_PER_SERIES)
    image_size = overrides.get("image_size", config.IMAGE_SIZE)
    batch_size = overrides.get("batch_size", config.BATCH_SIZE)
    workers = overrides.get("num_workers", 2)

    train_ds = KneeStudyDataset(
        train_frame, labels, volume_loader, n_slices, image_size, augment=True
    )
    valid_ds = KneeStudyDataset(
        valid_frame, labels, volume_loader, n_slices, image_size, augment=False
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True
    )

    model = KneeMRIModel(n_labels=len(labels), width=overrides.get("width", 32)).to(device)
    criterion = build_loss(compute_pos_weight(train_frame, labels).to(device))
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    output_dir.mkdir(parents=True, exist_ok=True)
    best = -1.0
    start_epoch = 0

    # --- Resume -----------------------------------------------------------
    # Kaggle caps a GPU session at 9 hours. Training that needs more than that
    # must be resumable, or a session ending is a session wasted. `last.pt`
    # carries optimiser and scheduler state as well as weights: resuming from
    # weights alone restarts Adam's moments and the LR schedule, which shows up
    # as a loss spike and a worse model than an uninterrupted run.
    resume_from = overrides.get("resume_from")
    if resume_from:
        resume_path = Path(resume_from)
        if resume_path.is_dir():
            resume_path = resume_path / f"last_fold{fold}.pt"
        if resume_path.exists():
            state = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimiser.load_state_dict(state["optimiser"])
            scheduler.load_state_dict(state["scheduler"])
            start_epoch = state["epoch"] + 1
            best = state.get("best", -1.0)
            print(f"resumed from {resume_path} at epoch {start_epoch} (best {best:.4f})")
        else:
            print(f"no checkpoint at {resume_path}; starting fresh")

    # Stop cleanly before the session is killed, rather than losing the epoch.
    time_budget_s = overrides.get("time_budget_s")
    began = time.time()

    predictions = targets = None

    for epoch in range(start_epoch, epochs):
        started = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, criterion, optimiser, device, True)
        valid_loss, predictions, targets = run_epoch(
            model, valid_loader, criterion, optimiser, device, False
        )
        scheduler.step()

        score = metrics.macro_auc(targets, predictions)
        print(
            f"  epoch {epoch:2d}  train {train_loss:.4f}  valid {valid_loss:.4f}  "
            f"macroAUC {score:.4f}  ({time.time() - started:.0f}s)"
        )

        # Always write `last` so the next session can pick up, even if this
        # epoch was not an improvement.
        torch.save(
            {
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "hparams": model.hparams,
                "preprocess": {"n_slices": n_slices, "image_size": image_size},
                "labels": labels,
                "fold": fold,
                "epoch": epoch,
                "best": max(best, score),
            },
            output_dir / f"last_fold{fold}.pt",
        )

        if score > best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "hparams": model.hparams,
                    # Inference MUST preprocess identically to training. Training at
                    # one slice count and inferring at another degrades silently:
                    # no error, just a worse score you cannot explain.
                    "preprocess": {"n_slices": n_slices, "image_size": image_size},
                    "labels": labels,
                    "fold": fold,
                    "score": score,
                },
                output_dir / f"fold{fold}.pt",
            )

        if time_budget_s is not None:
            elapsed = time.time() - began
            per_epoch = elapsed / (epoch - start_epoch + 1)
            if elapsed + per_epoch > time_budget_s:
                print(
                    f"  stopping at epoch {epoch}: {elapsed / 60:.0f} min used, "
                    f"another epoch (~{per_epoch / 60:.0f} min) would exceed the "
                    f"{time_budget_s / 60:.0f} min budget. Resume from "
                    f"last_fold{fold}.pt."
                )
                break

    if predictions is None:
        print(f"fold {fold}: nothing to do, already trained through epoch {epochs - 1}")
        return best

    print(metrics.score_report(targets, predictions, labels))
    print(f"fold {fold} best macro AUC: {best:.4f}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="checkpoint file, or a directory holding last_fold<N>.pt",
    )
    parser.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help="stop cleanly before this many minutes elapse (Kaggle caps GPU sessions at 9h)",
    )
    args = parser.parse_args()
    train_fold(
        args.fold,
        args.epochs,
        args.output,
        resume_from=args.resume_from,
        time_budget_s=args.time_budget_min * 60 if args.time_budget_min else None,
    )


if __name__ == "__main__":
    main()
