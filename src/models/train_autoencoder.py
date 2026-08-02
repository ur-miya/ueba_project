from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "train_autoencoder.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("train_autoencoder")


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude_cols = {
        "user", "day", "is_malicious", "scenarios", "scenario_labels"
    }
    return [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]


def train_model(
    model: Autoencoder,
    train_tensor: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
) -> Autoencoder:
    dataset = TensorDataset(train_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.to(device)
    model.train()

    for epoch in range(1, epochs + 1):
        losses = []
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        logger.info("Epoch %d/%d - train_loss=%.6f", epoch, epochs, float(np.mean(losses)))

    return model


def reconstruction_errors(model: Autoencoder, x: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = x.to(device)
        recon = model(x)
        errors = torch.mean((x - recon) ** 2, dim=1)
    return errors.cpu().numpy()


def find_best_threshold(
    errors: np.ndarray,
    labels: np.ndarray,
    min_percentile: float = 90.0,
    max_percentile: float = 99.9,
    n_steps: int = 200,
) -> tuple[float, dict]:
    best_thr = None
    best_stats = {"precision": 0.0, "recall": 0.0, "f1": -1.0, "percentile": None, "n_flagged": 0}

    for p in np.linspace(min_percentile, max_percentile, n_steps):
        thr = float(np.percentile(errors, p))
        preds = (errors > thr).astype(int)
        precision = precision_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)

        if f1 > best_stats["f1"]:
            best_thr = thr
            best_stats = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "percentile": float(p),
                "n_flagged": int(preds.sum()),
            }

    return best_thr, best_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train autoencoder anomaly detector")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    args = parser.parse_args()

    config = load_config()
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    reports_dir = PROJECT_ROOT / config["paths"].get("reports_dir", "reports")

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    calib_df = pd.read_parquet(processed_dir / "calib.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    feature_cols = get_feature_columns(train_df)
    logger.info("%d признаки", len(feature_cols))

    train_x = torch.tensor(train_df[feature_cols].values, dtype=torch.float32)
    val_x = torch.tensor(val_df[feature_cols].values, dtype=torch.float32)
    calib_x = torch.tensor(calib_df[feature_cols].values, dtype=torch.float32)
    test_x = torch.tensor(test_df[feature_cols].values, dtype=torch.float32)

    calib_y = calib_df["is_malicious"].values
    test_y = test_df["is_malicious"].values

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    model = Autoencoder(
        input_dim=len(feature_cols),
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )

    model = train_model(
        model,
        train_x,
        device,
        args.epochs,
        args.batch_size,
        args.lr,
        args.weight_decay,
    )

    val_errors = reconstruction_errors(model, val_x, device)
    calib_errors = reconstruction_errors(model, calib_x, device)
    threshold, calib_stats = find_best_threshold(calib_errors, calib_y)
    logger.info(
        "Порог подобран по calib: percentile=%.2f threshold=%.6f precision=%.3f recall=%.3f f1=%.3f flagged=%d",
        calib_stats["percentile"],
        threshold,
        calib_stats["precision"],
        calib_stats["recall"],
        calib_stats["f1"],
        calib_stats["n_flagged"],
    )

    test_errors = reconstruction_errors(model, test_x, device)
    test_pred = (test_errors > threshold).astype(int)

    test_precision = precision_score(test_y, test_pred, zero_division=0)
    test_recall = recall_score(test_y, test_pred, zero_division=0)
    test_f1 = f1_score(test_y, test_pred, zero_division=0)
    logger.info(
        "Оценка на test: precision=%.3f recall=%.3f f1=%.3f (n_malicious=%d, n_flagged=%d)",
        test_precision,
        test_recall,
        test_f1,
        int(test_y.sum()),
        int(test_pred.sum()),
    )

    usb_meta_path = models_dir / "usb_doc_iforest_meta.json"
    usb_model_path = models_dir / "usb_doc_iforest.joblib"
    usb_threshold_info = None

    if usb_meta_path.exists() and usb_model_path.exists():
        with open(usb_meta_path, "r", encoding="utf-8") as f:
            usb_threshold_info = json.load(f)
        logger.info(
            "usb/doc модель: threshold=%.6f, n_features=%d",
            float(usb_threshold_info["threshold"]),
            len(usb_threshold_info["feature_columns"]),
        )
    else:
        logger.info("usb/doc модель не найдена - используется только autoencoder")

    ensemble_pred = test_pred.copy()
    usb_test_pred = np.zeros_like(test_pred)
    usb_test_scores = np.zeros_like(test_errors, dtype=float)

    if usb_threshold_info is not None:
        usb_model = joblib.load(usb_model_path)
        usb_cols = [c for c in usb_threshold_info["feature_columns"] if c in test_df.columns]
        usb_test_x = (
            test_df[usb_cols]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        usb_test_scores = -usb_model.score_samples(usb_test_x)
        usb_test_pred = (usb_test_scores >= float(usb_threshold_info["threshold"])).astype(int)
        ensemble_pred = ((test_pred == 1) | (usb_test_pred == 1)).astype(int)

    ensemble_precision = precision_score(test_y, ensemble_pred, zero_division=0)
    ensemble_recall = recall_score(test_y, ensemble_pred, zero_division=0)
    ensemble_f1 = f1_score(test_y, ensemble_pred, zero_division=0)
    logger.info(
        "Ensemble на test: precision=%.3f recall=%.3f f1=%.3f (n_flagged=%d)",
        ensemble_precision,
        ensemble_recall,
        ensemble_f1,
        int(ensemble_pred.sum()),
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_columns": feature_cols,
            "threshold": float(threshold),
            "input_dim": len(feature_cols),
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
        },
        models_dir / "autoencoder_model.pt",
    )

    threshold_info = {
        "threshold": float(threshold),
        "calib_precision": calib_stats["precision"],
        "calib_recall": calib_stats["recall"],
        "calib_f1": calib_stats["f1"],
        "calib_percentile": calib_stats["percentile"],
        "test_precision": float(test_precision),
        "test_recall": float(test_recall),
        "test_f1": float(test_f1),
        "ensemble_precision": float(ensemble_precision),
        "ensemble_recall": float(ensemble_recall),
        "ensemble_f1": float(ensemble_f1),
        "usb_detector_used": usb_threshold_info is not None,
        "feature_count": len(feature_cols),
    }
    with open(models_dir / "autoencoder_threshold.json", "w", encoding="utf-8") as f:
        json.dump(threshold_info, f, ensure_ascii=False, indent=2)

    eval_df = test_df[[c for c in ["user", "day", "is_malicious", "scenario_labels"] if c in test_df.columns]].copy()
    eval_df["reconstruction_error"] = test_errors
    eval_df["predicted_anomaly"] = test_pred
    eval_df["usb_doc_score"] = usb_test_scores
    eval_df["usb_doc_pred"] = usb_test_pred
    eval_df["ensemble_pred"] = ensemble_pred
    eval_df.to_csv(reports_dir / "test_evaluation.csv", index=False)

    logger.info("Сохранено в %s и %s", models_dir, reports_dir)


if __name__ == "__main__":
    main()