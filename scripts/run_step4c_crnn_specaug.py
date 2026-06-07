from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_step4.config import Step4Config  # noqa: E402
from birdclef_step4.data import load_step4_dataset  # noqa: E402
from birdclef_step4.data_aug import SpecAugmentedDataset  # noqa: E402
from birdclef_step4.metrics import compute_fold_metrics, compute_per_label_metrics  # noqa: E402
from birdclef_step4.model_crnn import build_crnn_model  # noqa: E402


MODEL_NAME = "crnn_logmel_specaug"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "step4c"
TABLES_DIR = ARTIFACTS_DIR / "tables"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODELS_DIR = ARTIFACTS_DIR / "models"

SPECAUG_CONFIG = {
    "freq_mask_param": 24,
    "time_mask_param": 40,
    "num_freq_masks": 2,
    "num_time_masks": 2,
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    positive = np.sum(y_train, axis=0).astype(np.float32)
    negative = y_train.shape[0] - positive
    pos_weight = np.ones_like(positive, dtype=np.float32)
    valid = positive > 0
    pos_weight[valid] = negative[valid] / positive[valid]
    return torch.tensor(pos_weight, dtype=torch.float32)


def _eval(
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


def _save_checkpoint(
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
        "model_name": MODEL_NAME,
        "specaugment": SPECAUG_CONFIG,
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


def run_specaug_cv(config: Step4Config) -> dict[str, object]:
    spectrograms, labels, metadata_df, label_columns, _, dataset_info = load_step4_dataset(config)

    _set_seed(config.random_seed)
    splitter = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window_ids = metadata_df["window_id"].astype(str).tolist()
    oof_scores = np.zeros((labels.shape[0], labels.shape[1]), dtype=np.float32)
    fold_rows: list[dict[str, object]] = []
    epoch_rows: list[dict[str, object]] = []
    saved_paths: list[str] = []

    overall_start = time.perf_counter()
    for fold_index, (train_idx, valid_idx) in enumerate(splitter.split(spectrograms), start=1):
        train_dataset = SpecAugmentedDataset(
            spectrograms,
            labels,
            np.asarray(train_idx),
            train=True,
            seed=config.random_seed + fold_index,
            **SPECAUG_CONFIG,
        )
        valid_dataset = SpecAugmentedDataset(
            spectrograms,
            labels,
            np.asarray(valid_idx),
            train=False,
            **SPECAUG_CONFIG,
        )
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

        model = build_crnn_model(num_labels=len(label_columns), config=config).to(device)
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
            val_loss, _, _ = _eval(model, valid_loader, criterion, device)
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
        valid_loss, valid_scores, valid_targets = _eval(model, valid_loader, criterion, device)
        oof_scores[valid_idx, :] = valid_scores
        metrics = compute_fold_metrics(valid_targets.astype(np.int64), valid_scores, config.threshold)
        fold_elapsed = time.perf_counter() - fold_start

        ckpt_path = MODELS_DIR / f"best_model_fold{fold_index}.pt"
        _save_checkpoint(
            ckpt_path,
            model=model.cpu(),
            config=config,
            fold_index=fold_index,
            best_epoch=best_epoch,
            label_columns=label_columns,
        )
        saved_paths.append(str(ckpt_path.relative_to(ARTIFACTS_DIR)))
        model.to(device)

        fold_rows.append(
            {
                "model": MODEL_NAME,
                "fold": fold_index,
                "fit_seconds": round(fold_elapsed, 3),
                "best_epoch": best_epoch,
                "best_val_loss": float(best_val_loss),
                "final_val_loss": float(valid_loss),
                **metrics,
            }
        )
        print(
            f"[fold {fold_index}] best_epoch={best_epoch} val_loss={best_val_loss:.4f} "
            f"AUC={metrics['macro_roc_auc']:.4f} F1={metrics['macro_f1']:.4f} "
            f"mAP={metrics['mAP']:.4f} ({fold_elapsed:.1f}s)",
            flush=True,
        )

    total_elapsed = time.perf_counter() - overall_start

    cv_metrics = ["macro_roc_auc", "macro_f1", "macro_precision", "macro_recall", "mAP"]
    cv_row: dict[str, object] = {
        "model": MODEL_NAME,
        "fit_seconds": round(total_elapsed, 3),
    }
    for metric_name in cv_metrics:
        metric_values = [float(row[metric_name]) for row in fold_rows]
        cv_row[metric_name] = float(np.mean(metric_values)) if metric_values else 0.0
        cv_row[f"{metric_name}_std"] = float(np.std(metric_values)) if metric_values else 0.0

    oof_predictions = pd.DataFrame(oof_scores, columns=[f"{MODEL_NAME}__{label}" for label in label_columns])
    oof_predictions.insert(0, "window_id", window_ids)

    per_label_rows = compute_per_label_metrics(labels.astype(np.int64), oof_scores, label_columns)
    for row in per_label_rows:
        row["model"] = MODEL_NAME

    return {
        "cv_row": cv_row,
        "fold_rows": fold_rows,
        "per_label_rows": per_label_rows,
        "oof_predictions": oof_predictions,
        "epoch_history": pd.DataFrame(epoch_rows),
        "saved_paths": saved_paths,
        "device": str(device),
        "total_elapsed": total_elapsed,
        "dataset_info": dataset_info,
        "label_columns": label_columns,
    }


def _plot_specaug_comparison(
    crnn_cv_path: Path,
    specaug_cv_row: dict[str, object],
    output_path: Path,
) -> None:
    base_df = pd.read_csv(crnn_cv_path)
    base_row = base_df.iloc[0]
    rows = [
        {"model": "crnn (no aug)", "macro_roc_auc": float(base_row["macro_roc_auc"]), "mAP": float(base_row["mAP"]), "macro_f1": float(base_row["macro_f1"])},
        {"model": "crnn + SpecAugment", "macro_roc_auc": float(specaug_cv_row["macro_roc_auc"]), "mAP": float(specaug_cv_row["mAP"]), "macro_f1": float(specaug_cv_row["macro_f1"])},
    ]
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metrics = ["macro_roc_auc", "mAP", "macro_f1"]
    titles = ["Macro ROC-AUC", "mAP", "Macro F1"]
    colors = ["#264653", "#e76f51"]
    for ax, metric, title in zip(axes, metrics, titles):
        ax.bar(df["model"], df[metric], color=colors)
        ax.set_title(title)
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for index, value in enumerate(df[metric]):
            ax.text(index, value + 0.02, f"{value:.4f}", ha="center", fontsize=10)
    fig.suptitle("CRNN vs CRNN + SpecAugment (5-fold CV)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(epoch_history: pd.DataFrame, output_path: Path) -> None:
    grouped = epoch_history.groupby("epoch", as_index=False)[["train_loss", "val_loss"]].mean()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(grouped["epoch"], grouped["train_loss"], label="Train loss", color="#264653")
    ax.plot(grouped["epoch"], grouped["val_loss"], label="Validation loss", color="#e76f51")
    ax.set_title("CRNN + SpecAugment Training Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_json(path: Path, payload: dict[str, object] | list[object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def main() -> int:
    config = Step4Config.from_project_root(PROJECT_ROOT)
    for d in (ARTIFACTS_DIR, TABLES_DIR, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output dir:   {ARTIFACTS_DIR}")
    print(f"SpecAugment:  {SPECAUG_CONFIG}", flush=True)

    if not config.mel_specs_path.exists() or not config.label_array_path.exists():
        raise RuntimeError(
            "Step 4 cache not found. Run scripts/run_step4_mel_cache.py first to populate "
            f"{config.cache_dir}."
        )

    results = run_specaug_cv(config)

    pd.DataFrame([results["cv_row"]]).to_csv(TABLES_DIR / "cv_results.csv", index=False)
    pd.DataFrame(results["fold_rows"]).to_csv(TABLES_DIR / "fold_results.csv", index=False)
    pd.DataFrame(results["per_label_rows"]).to_csv(TABLES_DIR / "per_label_results.csv", index=False)
    results["oof_predictions"].to_csv(TABLES_DIR / "oof_predictions.csv", index=False)
    results["epoch_history"].to_csv(TABLES_DIR / "epoch_history.csv", index=False)

    training_qc = {
        "model": MODEL_NAME,
        "sample_count": int(results["dataset_info"]["sample_count"]),
        "label_column_count": int(results["dataset_info"]["label_column_count"]),
        "spectrogram_shape": list(map(int, results["dataset_info"]["spectrogram_shape"])),
        "fit_seconds": round(float(results["total_elapsed"]), 3),
        "device": results["device"],
        "saved_model_count": len(results["saved_paths"]),
        "n_splits": config.n_splits,
        "random_seed": config.random_seed,
        "specaugment": SPECAUG_CONFIG,
        "model_summary": {
            "architecture": "Conv2d(1->32->64->128) + AdaptiveAvgPool2d((1, 32)) + BiLSTM(hidden=64) + Linear",
            "lstm_hidden": 64,
            "time_steps_after_pool": 32,
            "dropout": config.dropout,
        },
        "saved_model_paths": results["saved_paths"],
    }
    _write_json(TABLES_DIR / "training_qc.json", training_qc)

    base_cv_path = PROJECT_ROOT / "artifacts" / "step4b" / "tables" / "cv_results.csv"
    if base_cv_path.exists():
        _plot_specaug_comparison(base_cv_path, results["cv_row"], FIGURES_DIR / "crnn_vs_specaug.png")

        base_row = pd.read_csv(base_cv_path).iloc[0]
        delta_summary = {
            "baseline_crnn": {
                "macro_roc_auc": float(base_row["macro_roc_auc"]),
                "mAP": float(base_row["mAP"]),
                "macro_f1": float(base_row["macro_f1"]),
            },
            "crnn_specaug": {
                "macro_roc_auc": float(results["cv_row"]["macro_roc_auc"]),
                "mAP": float(results["cv_row"]["mAP"]),
                "macro_f1": float(results["cv_row"]["macro_f1"]),
            },
            "deltas": {
                "macro_roc_auc": float(results["cv_row"]["macro_roc_auc"]) - float(base_row["macro_roc_auc"]),
                "mAP": float(results["cv_row"]["mAP"]) - float(base_row["mAP"]),
                "macro_f1": float(results["cv_row"]["macro_f1"]) - float(base_row["macro_f1"]),
            },
            "specaugment": SPECAUG_CONFIG,
            "n_splits": config.n_splits,
            "random_seed": config.random_seed,
        }
        _write_json(TABLES_DIR / "specaug_delta_summary.json", delta_summary)

    _plot_training_curves(results["epoch_history"], FIGURES_DIR / "specaug_training_curves.png")

    artifact_manifest = {
        "tables": [
            "cv_results.csv",
            "fold_results.csv",
            "per_label_results.csv",
            "oof_predictions.csv",
            "epoch_history.csv",
            "training_qc.json",
            "specaug_delta_summary.json",
        ],
        "figures": ["crnn_vs_specaug.png", "specaug_training_curves.png"],
        "files": results["saved_paths"],
    }
    _write_json(ARTIFACTS_DIR / "artifact_manifest.json", artifact_manifest)

    print("\n=== CRNN + SpecAugment 5-fold CV summary ===", flush=True)
    print(
        f"Macro ROC-AUC = {results['cv_row']['macro_roc_auc']:.4f} ± {results['cv_row']['macro_roc_auc_std']:.4f}\n"
        f"Macro F1      = {results['cv_row']['macro_f1']:.4f} ± {results['cv_row']['macro_f1_std']:.4f}\n"
        f"mAP           = {results['cv_row']['mAP']:.4f} ± {results['cv_row']['mAP_std']:.4f}\n"
        f"Total time    = {results['total_elapsed']:.1f}s on {results['device']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
