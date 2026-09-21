"""Inference and submission writing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config, data
from .dataset import KneeStudyDataset
from .model import KneeMRIModel


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[KneeMRIModel, list[str], dict]:
    """Rebuild a model exactly as it was trained.

    Returns the preprocessing settings alongside the model because inference has
    to reproduce them. Reconstructing from `config` defaults instead is the bug
    this signature exists to prevent.
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    labels = payload["labels"]

    if "hparams" not in payload:
        raise KeyError(
            f"{path} has no 'hparams'; it predates checkpoint versioning and the "
            f"architecture cannot be reconstructed safely. Retrain it."
        )

    model = KneeMRIModel(**payload["hparams"]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()

    preprocess = payload.get(
        "preprocess",
        {"n_slices": config.SLICES_PER_SERIES, "image_size": config.IMAGE_SIZE},
    )
    return model, labels, preprocess


@torch.no_grad()
def predict_frame(
    models,
    frame,
    labels,
    volume_loader=None,
    batch_size=config.BATCH_SIZE,
    preprocess: dict | None = None,
):
    """Average the sigmoid outputs of an ensemble of fold checkpoints.

    Averaging probabilities rather than logits is the safer default for a
    ranking metric: a single fold that saturates near 0 or 1 dominates a logit
    mean and can drag the ensemble below its own members.
    """
    device = next(models[0].parameters()).device
    preprocess = preprocess or {}
    dataset = KneeStudyDataset(
        frame,
        labels,
        volume_loader,
        n_slices=preprocess.get("n_slices", config.SLICES_PER_SERIES),
        image_size=preprocess.get("image_size", config.IMAGE_SIZE),
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    chunks, ids = [], []
    for volume, _, study_ids in loader:
        volume = volume.to(device)
        fold_predictions = [torch.sigmoid(model(volume)[0]) for model in models]
        chunks.append(torch.stack(fold_predictions).mean(0).float().cpu().numpy())
        ids.extend(study_ids)

    return np.concatenate(chunks), ids


def write_submission(
    predictions: np.ndarray,
    study_ids: list[str],
    labels: list[str],
    id_column: str,
    path: Path = Path("submission.csv"),
) -> pd.DataFrame:
    """Write submission.csv.

    The column order and id spelling must match sample_submission.csv exactly.
    Build the frame from the sample rather than from `labels` when you have it:
    a silently reordered set of twelve columns scores like noise and looks like
    a modelling failure.
    """
    frame = pd.DataFrame(predictions, columns=labels)
    frame.insert(0, id_column, study_ids)
    frame.to_csv(path, index=False)
    return frame


def align_to_sample(frame: pd.DataFrame, sample_path: Path, id_column: str) -> pd.DataFrame:
    """Reindex predictions onto sample_submission's exact rows and columns."""
    sample = pd.read_csv(sample_path)
    merged = sample[[id_column]].merge(frame, on=id_column, how="left")
    missing = merged.isna().any(axis=1).sum()
    if missing:
        # A study the model failed on must still get a row. 0.5 is the neutral
        # value for a ranking metric: it asserts no ordering either way.
        print(f"WARNING: {missing} studies had no prediction; filling 0.5")
        merged = merged.fillna(0.5)
    return merged[sample.columns]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = sorted(Path("outputs").glob("fold*.pt"))
    if not checkpoints:
        raise FileNotFoundError("no fold checkpoints in outputs/")

    models, labels, preprocess = [], None, None
    for path in checkpoints:
        model, labels, preprocess = load_checkpoint(path, device)
        models.append(model)

    test = pd.read_csv(config.data_dir() / "test.csv")
    id_column = config.resolve_id_column(test)
    predictions, ids = predict_frame(models, test, labels, preprocess=preprocess)
    frame = write_submission(predictions, ids, labels, id_column)
    print(frame.head())


if __name__ == "__main__":
    main()
