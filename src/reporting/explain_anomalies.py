from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "explain_anomalies.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("explain_anomalies")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def baseline_summary(train_df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    summary = {}
    for c in cols:
        s = pd.to_numeric(train_df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        summary[c] = (float(s.mean()), float(s.std(ddof=0) or 1.0))
    return summary


def reason_from_row(row: pd.Series) -> str:
    reasons = []
    if row.get("sess_n_usb_doc", 0) > 0:
        reasons.append("session USB+document activity")
    if row.get("sess_n_usb_and_file", 0) > 0:
        reasons.append("session USB+file overlap")
    if row.get("device_n_connect_after_hours", 0) > 0:
        reasons.append("after-hours USB usage")
    if row.get("file_n_after_hours", 0) > 0:
        reasons.append("after-hours file activity")
    if row.get("http_n_wikileaks", 0) > 0:
        reasons.append("wikileaks access")
    if row.get("email_n_external", 0) > 0:
        reasons.append("external email activity")
    if row.get("http_n_keylogger", 0) > 0:
        reasons.append("keylogger-related browsing")
    return ", ".join(reasons) if reasons else "deviation from personal historical baseline"


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain anomalies from inference output")
    parser.add_argument("--input-csv", type=str, default="reports/inference_results.csv")
    parser.add_argument("--output-csv", type=str, default="reports/anomaly_explanations.csv")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    config = load_config()
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    train_path = processed_dir / "train.parquet"
    infer_path = PROJECT_ROOT / args.input_csv
    out_path = PROJECT_ROOT / args.output_csv

    infer_df = pd.read_csv(infer_path, low_memory=False)
    infer_df["day"] = pd.to_datetime(infer_df["day"]).dt.date
    anom = infer_df[infer_df["predicted_anomaly"] == 1].copy()

    if anom.empty:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        anom.to_csv(out_path, index=False)
        logger.info("Аномалий не найдено. Сохранен пустой файл: %s", out_path)
        return

    train_df = pd.read_parquet(train_path)
    numeric_cols = [
        c for c in train_df.columns
        if c in anom.columns and c not in {"is_malicious"} and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    stats = baseline_summary(train_df, numeric_cols)

    top_baseline_features = []
    top_baseline_details = []
    analyst_comments = []
    for _, row in anom.iterrows():
        zscores = []
        for c in numeric_cols:
            mean_c, std_c = stats[c]
            val = pd.to_numeric(row.get(c, 0.0), errors="coerce")
            if pd.isna(val):
                val = 0.0
            z = abs((float(val) - mean_c) / (std_c if std_c != 0 else 1.0))
            zscores.append((c, z, float(val), mean_c))
        zscores.sort(key=lambda x: x[1], reverse=True)
        top = zscores[: args.top_k]
        top_baseline_features.append(", ".join([t[0] for t in top]))
        top_baseline_details.append("; ".join([f"{c}: value={v:.3f}, train_mean={m:.3f}, z={z:.2f}" for c, z, v, m in top]))
        analyst_comments.append(reason_from_row(row))

    anom["top_baseline_deviation_features"] = top_baseline_features
    anom["top_baseline_deviation_details"] = top_baseline_details
    anom["analyst_comment"] = analyst_comments

    out_path.parent.mkdir(parents=True, exist_ok=True)
    anom.to_csv(out_path, index=False)
    logger.info("Объяснение аномалий сохранено: rows=%d path=%s", len(anom), out_path)

if __name__ == "__main__":
    main()