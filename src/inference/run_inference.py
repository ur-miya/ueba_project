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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "run_inference.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("run_inference")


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


def load_autoencoder(models_dir: Path, device: torch.device) -> tuple[Autoencoder, list[str], float]:
    checkpoint_path = models_dir / "autoencoder_model.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model = Autoencoder(
            input_dim=int(checkpoint["input_dim"]),
            latent_dim=int(checkpoint.get("latent_dim", 16)),
            hidden_dim=int(checkpoint.get("hidden_dim", 64)),
            dropout=float(checkpoint.get("dropout", 0.1)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, list(checkpoint["feature_columns"]), float(checkpoint["threshold"])

    legacy_model_path = models_dir / "autoencoder.pt"
    legacy_meta_path = models_dir / "threshold.json"
    if legacy_model_path.exists() and legacy_meta_path.exists():
        with open(legacy_meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        feature_cols = list(meta.get("feature_cols") or meta.get("feature_columns") or [])
        if not feature_cols:
            raise ValueError(f"В {legacy_meta_path} не указаны feature_cols")
        model = Autoencoder(
            input_dim=len(feature_cols),
            latent_dim=int(meta.get("latent_dim", 16)),
            hidden_dim=int(meta.get("hidden_dim", 64)),
            dropout=float(meta.get("dropout", 0.1)),
        )
        state = torch.load(legacy_model_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        logger.info("Загружена модель: autoencoder_model.pt и autoencoder_threshold.json")
        return model, feature_cols, float(meta["threshold"])

    raise FileNotFoundError(
        f"Не найдена модель в {models_dir}: ожидается autoencoder_model.pt "
        "или autoencoder_model.pt и autoencoder_threshold.json"
    )


def load_usb_detector(models_dir: Path) -> tuple[object | None, dict | None]:
    usb_model_path = models_dir / "usb_doc_iforest.joblib"
    usb_meta_path = models_dir / "usb_doc_iforest_meta.json"
    if not (usb_model_path.exists() and usb_meta_path.exists()):
        return None, None
    usb_model = joblib.load(usb_model_path)
    with open(usb_meta_path, "r", encoding="utf-8") as f:
        usb_meta = json.load(f)
    return usb_model, usb_meta


def prepare_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    missing = [c for c in feature_cols if c not in out.columns]
    if missing:
        logger.warning("Отсутствующие признаки (%d) будут заполнены нулями: %s", len(missing), missing[:10])

    for col in feature_cols:
        if col not in out.columns:
            out[col] = 0.0

    out[feature_cols] = (
        out[feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    stale_cols = [c for c in ("predicted_anomaly", "reconstruction_error", "predicted_anomaly_ae") if c in out.columns]
    if stale_cols:
        out = out.drop(columns=stale_cols)
    return out


def reconstruction_details(
    model: nn.Module, x: torch.Tensor, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        x = x.to(device)
        recon = model(x)
        sq = (recon - x) ** 2
        mse = sq.mean(dim=1).cpu().numpy()
        return mse, x.cpu().numpy(), recon.cpu().numpy()


def explain_top_features(
    x_np: np.ndarray, recon_np: np.ndarray, feature_cols: list[str], top_k: int = 5
) -> tuple[list[str], str]:
    err = np.square(recon_np - x_np)
    idx = np.argsort(err)[::-1][:top_k]
    feats = [feature_cols[i] for i in idx]
    pairs = [f"{feature_cols[i]}={err[i]:.4f}" for i in idx]
    return feats, "; ".join(pairs)


def classify_anomaly_reason(row: pd.Series) -> str:
    if row.get("sess_n_usb_doc", 0) > 0 or row.get("risk_session_usb_doc", 0) > 0:
        return "Возможное копирование документов на съёмный носитель"
    if row.get("http_n_wikileaks", 0) > 0 or row.get("email_n_external", 0) > 0:
        return "Возможная утечка через внешний ресурс или внешнюю коммуникацию"
    if row.get("http_n_keylogger", 0) > 0 or row.get("risk_admin_like_keylogger_email", 0) > 0:
        return "Возможное злоупотребление привилегиями или компрометация учётной записи"
    if row.get("device_n_connect_after_hours", 0) > 0 and row.get("file_n_after_hours", 0) > 0:
        return "Подозрительная after-hours активность с USB и файлами"
    return "Аномальное поведение относительно исторического профиля"


def score_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    model: nn.Module,
    threshold: float,
    device: torch.device,
) -> pd.DataFrame:
    x = torch.tensor(df[feature_cols].values, dtype=torch.float32)
    mse, x_np, recon_np = reconstruction_details(model, x, device)

    out = df.copy()
    out["reconstruction_error"] = mse
    out["predicted_anomaly_ae"] = (out["reconstruction_error"] > threshold).astype(int)

    top_feature_names: list[str] = []
    top_feature_details: list[str] = []
    explanations: list[str] = []
    for i in range(len(out)):
        feats, details = explain_top_features(x_np[i], recon_np[i], feature_cols)
        top_feature_names.append(", ".join(feats))
        top_feature_details.append(details)
        explanations.append(classify_anomaly_reason(out.iloc[i]))

    out["top_error_features"] = top_feature_names
    out["top_error_feature_details"] = top_feature_details
    out["security_explanation"] = explanations
    return out


def simulate_stream(
    df: pd.DataFrame,
    feature_cols: list[str],
    model: nn.Module,
    threshold: float,
    device: torch.device,
    batch_mode: str,
) -> pd.DataFrame:
    if "day" not in df.columns:
        if batch_mode == "day":
            logger.warning("Колонка day отсутствует. Используется batch-mode = full")
            batch_mode = "full"
        scored = score_windows(df, feature_cols, model, threshold, device)
        return scored

    work = df.sort_values(["day", "user"] if "user" in df.columns else ["day"]).reset_index(drop=True).copy()
    work["day"] = pd.to_datetime(work["day"])

    scored_parts: list[pd.DataFrame] = []
    if batch_mode == "day":
        for day, group in work.groupby("day", sort=True):
            logger.info("Scoring window day=%s rows=%d", day.date(), len(group))
            scored_parts.append(score_windows(group, feature_cols, model, threshold, device))
    else:
        logger.info("Scoring full batch rows=%d", len(work))
        scored_parts.append(score_windows(work, feature_cols, model, threshold, device))

    result = pd.concat(scored_parts, ignore_index=True)
    result["day"] = pd.to_datetime(result["day"]).dt.date
    return result


def apply_usb_scores(
    df: pd.DataFrame,
    usb_model: object,
    usb_meta: dict,
    min_usb_events: int = 1,
    min_doc_events: int = 1,
    min_zscore: float = 1.5,
) -> pd.DataFrame:
    out = df.copy()

    out["usb_doc_score"] = 0.0
    out["usb_doc_pred_raw"] = 0
    out["usb_doc_gate"] = 0
    out["usb_doc_pred"] = 0

    usb_cols = [c for c in usb_meta["feature_columns"] if c in out.columns]
    missing_usb = [c for c in usb_meta["feature_columns"] if c not in out.columns]
    if missing_usb:
        logger.warning("usb/doc: отсутствующие признаки (%d) заполнены нулями", len(missing_usb))
        for col in missing_usb:
            out[col] = 0.0
        usb_cols = list(usb_meta["feature_columns"])

    usb_x = (
        out[usb_cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    out["usb_doc_score"] = -usb_model.score_samples(usb_x)
    out["usb_doc_pred_raw"] = (out["usb_doc_score"] >= float(usb_meta["threshold"])).astype(int)
    out["usb_doc_gate"] = build_usb_doc_gate(
        out,
        min_usb_events=min_usb_events,
        min_doc_events=min_doc_events,
        min_zscore=min_zscore,
    )
    out["usb_doc_pred"] = (
        (out["usb_doc_pred_raw"] == 1) & (out["usb_doc_gate"] == 1)
    ).astype(int)

    return out


def apply_ensemble(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["predicted_anomaly"] = ((out["predicted_anomaly_ae"] == 1) | (out["usb_doc_pred"] == 1)).astype(int)
    return out


def load_input_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Файл для инференса не найден: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    return pd.read_parquet(path)


def resolve_input_path(args: argparse.Namespace, config: dict) -> Path:
    if args.input:
        candidate = Path(args.input)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate

    stream_dir = PROJECT_ROOT / config["paths"]["stream_sim_dir"]
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    return stream_dir / "stream_sim.parquet" if args.default_source == "stream_sim" else processed_dir / "user_day_features.parquet"

def build_usb_doc_gate(
    df: pd.DataFrame,
    min_usb_events: int = 1,
    min_doc_events: int = 1,
    min_zscore: float = 1.5,
) -> np.ndarray:
    def get_num(col: str) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        return pd.Series(0.0, index=df.index, dtype=float)

    usb_present = get_num("device_n_connect") >= min_usb_events
    doc_present = (
        (get_num("file_n_doc_ext") >= min_doc_events) |
        (get_num("sess_n_usb_doc") >= min_doc_events) |
        (get_num("usb_file_same_hour_doc_events") >= min_doc_events)
    )
    drift_present = (
        (get_num("device_n_connect_z_7d") >= min_zscore) |
        (get_num("file_n_doc_ext_z_7d") >= min_zscore) |
        (get_num("sess_n_usb_doc_z_7d") >= min_zscore) |
        (get_num("risk_usb_doc_high_user_deviation") > 0)
    )

    return (usb_present & doc_present & drift_present).astype(int).values

def main() -> None:
    parser = argparse.ArgumentParser(description="Run anomaly inference (autoencoder and optional usb/doc ensemble)")
    parser.add_argument(
        "--input",
        "--input-path",
        dest="input",
        type=str,
        default=None,
        help="Parquet/csv для инференса (по умолчанию stream_sim.parquet)",
    )
    parser.add_argument("--batch-mode", type=str, default="day", choices=["day", "full"])
    parser.add_argument("--output-csv", type=str, default="reports/inference_results.csv")
    parser.add_argument(
        "--default-source",
        type=str,
        default="stream_sim",
        choices=["stream_sim", "processed"],
        help="Источник по умолчанию",
    )
    args = parser.parse_args()

    config = load_config()
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    input_path = resolve_input_path(args, config)
    out_path = PROJECT_ROOT / args.output_csv

    logger.info("Загрузка датасета для inference: %s", input_path)
    df = load_input_data(input_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device for inference: %s", device)

    model, feature_cols, threshold = load_autoencoder(models_dir, device)
    logger.info("Загружен autoencoder: threshold=%.6f, n_features=%d", threshold, len(feature_cols))

    usb_model, usb_meta = load_usb_detector(models_dir)
    if usb_model is not None and usb_meta is not None:
        logger.info(
            "Загружена usb/doc модель: threshold=%.6f, n_features=%d",
            float(usb_meta["threshold"]),
            len(usb_meta["feature_columns"]),
        )
        usb_gating = usb_meta.get("gating", {})
        usb_min_events = int(usb_gating.get("min_usb_events", 1))
        usb_min_doc_events = int(usb_gating.get("min_doc_events", 1))
        usb_min_zscore = float(usb_gating.get("min_zscore", 1.5))
    else:
        logger.info("usb/doc модель не найдена. Инференс только по autoencoder")
        usb_min_events = 1
        usb_min_doc_events = 1
        usb_min_zscore = 1.5

    df = prepare_features(df, feature_cols)
    result = simulate_stream(df, feature_cols, model, threshold, device, args.batch_mode)


    result["usb_doc_score"] = 0.0
    result["usb_doc_pred_raw"] = 0
    result["usb_doc_gate"] = 0
    result["usb_doc_pred"] = 0

    if usb_model is not None and usb_meta is not None:
        result = apply_usb_scores(
            result,
            usb_model,
            usb_meta,
            min_usb_events=usb_min_events,
            min_doc_events=usb_min_doc_events,
            min_zscore=usb_min_zscore,
        )

    result = apply_ensemble(result)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)

    logger.info(
        "Inference complete: rows=%d, ae_flagged=%d, usb_raw_flagged=%d, usb_gate_pass=%d, usb_flagged=%d, ensemble_flagged=%d, saved=%s",
        len(result),
        int(result["predicted_anomaly_ae"].sum()),
        int(result["usb_doc_pred_raw"].sum()),
        int(result["usb_doc_gate"].sum()),
        int(result["usb_doc_pred"].sum()),
        int(result["predicted_anomaly"].sum()),
        out_path,
    )


if __name__ == "__main__":
    main()
