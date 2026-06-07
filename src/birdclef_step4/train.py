from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .config import Step4Config
from .data import BirdCLEFWindowDataset
from .metrics import compute_fold_metrics, compute_per_label_metrics
from .model import build_cnn_model


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _collate_loss_and_probs(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    losses: list[float] = []
    score_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
            labels = labels.to(device=device, dtype=torch.float32, non_blocking=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)
            losses.append(float(loss.item()))
            score_chunks.append(probs.detach().cpu().numpy())
            label_chunks.append(labels.detach().cpu().numpy())
    mean_loss = float(np.mean(losses)) if losses else 0.0
    return mean_loss, np.vstack(score_chunks), np.vstack(label_chunks)


def _build_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    positive = np.sum(y_train, axis=0).astype(np.float32)
    negative = y_train.shape[0] - positive
    pos_weight = np.ones_like(positive, dtype=np.float32)
    valid = positive > 0
    pos_weight[valid] = negative[valid] / positive[valid]
    return torch.tensor(pos_weight, dtype=torch.float32)


def _save_model_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    config: Step4Config,
    fold_index: int,
    best_epoch: int,
    label_columns: list[str],
) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "fold": fold_index,
        "best_epoch": best_epoch,
        "label_columns": label_columns,
        "config": {
            "sample_rate": config.sample_rate,
            "duration_seconds": config.duration_seconds,
            "n_fft": config.n_fft,
            "hop_length": config.hop_length,
            "win_length": config.win_length,
            "n_mels": config.n_mels,
            "f_min": config.f_min,
            "f_max": config.f_max,
            "top_db": config.top_db,
            "dropout": config.dropout,
        },
    }
    torch.save(payload, path)


def run_cv_training(
    config: Step4Config,
    *,
    spectrograms: np.ndarray,
    labels: np.ndarray,
    metadata_df: pd.DataFrame,
    label_columns: list[str],
) -> dict[str, object]:
    _set_random_seed(config.random_seed)

    splitter = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window_ids = metadata_df["window_id"].astype(str).tolist()
    oof_scores = np.zeros((labels.shape[0], labels.shape[1]), dtype=np.float32)
    fold_rows: list[dict[str, object]] = []
    epoch_rows: list[dict[str, object]] = []
    saved_model_paths: list[str] = []
    model_timings: dict[str, float] = {}
    skipped_sample_count = 0

    model_start = time.perf_counter()
    for fold_index, (train_idx, valid_idx) in enumerate(splitter.split(spectrograms), start=1):
        train_dataset = BirdCLEFWindowDataset(spectrograms, labels, np.asarray(train_idx))
        valid_dataset = BirdCLEFWindowDataset(spectrograms, labels, np.asarray(valid_idx))
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
        )

        model = build_cnn_model(num_labels=len(label_columns), config=config).to(device)
        pos_weight = _build_pos_weight(labels[train_idx]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=config.scheduler_patience)

        best_state: dict[str, torch.Tensor] | None = None
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        fold_start = time.perf_counter()

        for epoch in range(1, config.max_epochs + 1):
            model.train()
            train_losses: list[float] = []
            for inputs, batch_labels in train_loader:
                inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
                batch_labels = batch_labels.to(device=device, dtype=torch.float32, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = criterion(logits, batch_labels)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))

            train_loss = float(np.mean(train_losses)) if train_losses else 0.0
            val_loss, _, _ = _collate_loss_and_probs(model, valid_loader, criterion, device)
            scheduler.step(val_loss)
            current_lr = float(optimizer.param_groups[0]["lr"])
            epoch_rows.append(
                {
                    "fold": fold_index,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "learning_rate": current_lr,
                }
            )

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= config.early_stopping_patience:
                break

        if best_state is None:
            raise RuntimeError(f"Fold {fold_index} did not produce a valid checkpoint.")

        model.load_state_dict(best_state)
        valid_loss, valid_scores, valid_targets = _collate_loss_and_probs(model, valid_loader, criterion, device)
        oof_scores[valid_idx, :] = valid_scores
        metrics = compute_fold_metrics(valid_targets.astype(np.int64), valid_scores, config.threshold)
        fold_elapsed = time.perf_counter() - fold_start

        model_path = config.models_dir / f"best_model_fold{fold_index}.pt"
        _save_model_checkpoint(
            model_path,
            model=model.cpu(),
            config=config,
            fold_index=fold_index,
            best_epoch=best_epoch,
            label_columns=label_columns,
        )
        saved_model_paths.append(str(model_path.relative_to(config.artifacts_dir)))
        model.to(device)

        fold_rows.append(
            {
                "model": "cnn_logmel",
                "fold": fold_index,
                "fit_seconds": round(fold_elapsed, 3),
                "best_epoch": best_epoch,
                "best_val_loss": float(best_val_loss),
                "final_val_loss": float(valid_loss),
                **metrics,
            }
        )

    total_elapsed = time.perf_counter() - model_start
    model_timings["cnn_logmel"] = round(total_elapsed, 3)

    cv_metrics = ["macro_roc_auc", "macro_f1", "macro_precision", "macro_recall", "mAP"]
    cv_row: dict[str, object] = {
        "model": "cnn_logmel",
        "fit_seconds": round(total_elapsed, 3),
    }
    for metric_name in cv_metrics:
        metric_values = [float(row[metric_name]) for row in fold_rows]
        cv_row[metric_name] = float(np.mean(metric_values)) if metric_values else 0.0
        cv_row[f"{metric_name}_std"] = float(np.std(metric_values)) if metric_values else 0.0

    oof_predictions = pd.DataFrame(oof_scores, columns=[f"cnn_logmel__{label}" for label in label_columns])
    oof_predictions.insert(0, "window_id", window_ids)

    per_label_rows = compute_per_label_metrics(labels.astype(np.int64), oof_scores, label_columns)
    for row in per_label_rows:
        row["model"] = "cnn_logmel"

    return {
        "cv_results": [cv_row],
        "fold_results": fold_rows,
        "per_label_results": per_label_rows,
        "oof_predictions": oof_predictions,
        "epoch_history": pd.DataFrame(epoch_rows),
        "model_timings": model_timings,
        "saved_model_paths": saved_model_paths,
        "device": str(device),
        "skipped_sample_count": skipped_sample_count,
    }
