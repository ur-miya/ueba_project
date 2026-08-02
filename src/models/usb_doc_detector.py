from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "usb_doc_detector.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("usb_doc_detector")

USB_DOC_FEATURES = [
    "device_n_connect",
    "device_n_connect_after_hours",
    "device_n_connect_weekend",
    "device_usb_hours_with_connect",
    "device_usb_connect_burst_max",
    "device_connect_after_hours_ratio",
    "device_connect_weekend_ratio",
    "file_n_events",
    "file_n_doc_ext",
    "file_doc_ratio",
    "file_n_after_hours",
    "usb_file_same_hour_events",
    "usb_file_same_hour_doc_events",
    "usb_hours_with_file_activity",
    "sess_total_usb_connects",
    "sess_total_file_events",
    "sess_total_file_doc_events",
    "sess_n_usb_and_file",
    "sess_n_usb_doc",
    "sess_n_after_hours",
    "sess_usb_doc_ratio",
    "sess_usb_file_ratio",
    "after_hours_total_activity",
    "after_hours_total_ratio",
    "usb_to_file_ratio",
    "usb_doc_overlap_ratio",
    "risk_after_hours_usb",
    "risk_usb_after_hours_files",
    "risk_jobsearch_usb_doc",
    "risk_usb_file_window",
    "risk_session_usb_doc",
    "risk_session_after_hours_usb_file",
    "risk_weekend_usb_doc",
    "risk_usb_doc_high_user_deviation",
    "device_n_connect_z_7d",
    "device_n_connect_after_hours_z_7d",
    "device_usb_connect_burst_max_z_7d",
    "file_n_doc_ext_z_7d",
    "file_doc_ratio_z_7d",
    "usb_file_same_hour_doc_events_z_7d",
    "sess_n_usb_doc_z_7d",
    "after_hours_total_activity_z_7d",
    "device_n_connect_ratio_to_mean_7d",
    "file_n_doc_ext_ratio_to_mean_7d",
    "sess_n_usb_doc_ratio_to_mean_7d",
    "device_n_connect_is_spike_7d",
    "file_n_doc_ext_is_spike_7d",
    "sess_n_usb_doc_is_spike_7d",
]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_point_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def get_num(col: str) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        return pd.Series(0.0, index=df.index, dtype=float)

    def sdiv(a: pd.Series, b: pd.Series) -> pd.Series:
        return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if "usb_doc_overlap_ratio" not in df.columns:
        df["usb_doc_overlap_ratio"] = sdiv(get_num("usb_file_same_hour_doc_events"), get_num("file_n_doc_ext"))

    if "after_hours_total_activity" not in df.columns:
        df["after_hours_total_activity"] = (
            get_num("logon_n_after_hours") +
            get_num("device_n_after_hours") +
            get_num("email_n_after_hours") +
            get_num("file_n_after_hours")
        )

    if "total_activity" not in df.columns:
        df["total_activity"] = (
            get_num("logon_n_events") +
            get_num("device_n_events") +
            get_num("email_n_events") +
            get_num("file_n_events") +
            get_num("http_n_requests")
        )

    if "after_hours_total_ratio" not in df.columns:
        df["after_hours_total_ratio"] = sdiv(get_num("after_hours_total_activity"), get_num("total_activity"))

    if "usb_to_file_ratio" not in df.columns:
        df["usb_to_file_ratio"] = sdiv(get_num("device_n_connect"), get_num("file_n_events"))

    if "risk_weekend_usb_doc" not in df.columns:
        df["risk_weekend_usb_doc"] = ((get_num("device_n_connect_weekend") > 0) & (get_num("file_n_doc_ext") > 0)).astype(int)

    if "risk_usb_doc_high_user_deviation" not in df.columns:
        df["risk_usb_doc_high_user_deviation"] = (
            (get_num("sess_n_usb_doc_z_7d") > 2.0) |
            (get_num("file_n_doc_ext_z_7d") > 2.0) |
            (get_num("device_n_connect_z_7d") > 2.0)
        ).astype(int)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in USB_DOC_FEATURES if c in df.columns]


def prepare_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df[feature_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X


def fit_threshold_from_calib(
    scores: np.ndarray,
    labels: np.ndarray,
    min_percentile: float = 95.0,
    max_percentile: float = 99.9,
    n_steps: int = 120,
) -> tuple[float, dict]:
    best_thr = None
    best_stats = {"precision": 0.0, "recall": 0.0, "f1": -1.0, "percentile": None, "n_flagged": 0}

    for p in np.linspace(min_percentile, max_percentile, n_steps):
        thr = float(np.percentile(scores, p))
        preds = (scores >= thr).astype(int)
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
    parser = argparse.ArgumentParser(description="Train usb/doc specialist anomaly detector")
    parser.add_argument("--contamination", type=float, default=0.01)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-percentile", type=float, default=95.0)
    parser.add_argument("--max-percentile", type=float, default=99.9)
    parser.add_argument("--min-usb-events", type=int, default=1)
    parser.add_argument("--min-doc-events", type=int, default=1)
    parser.add_argument("--min-zscore", type=float, default=1.5)
    args = parser.parse_args()

    config = load_config()
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]
    reports_dir = PROJECT_ROOT / config["paths"].get("reports_dir", "reports")

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    calib_df = pd.read_parquet(processed_dir / "calib.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    train_df = ensure_point_features(train_df)
    calib_df = ensure_point_features(calib_df)
    test_df = ensure_point_features(test_df)

    feature_cols = get_feature_columns(train_df)
    if not feature_cols:
        raise ValueError("Не найдено usb/doc feature-колонок для обучения")

    logger.info("usb/doc признаки: %d", len(feature_cols))
    logger.info("Feature-колонки: %s", feature_cols)

    X_train = prepare_matrix(train_df, feature_cols)
    X_calib = prepare_matrix(calib_df, feature_cols)
    X_test = prepare_matrix(test_df, feature_cols)
    y_calib = calib_df["is_malicious"].fillna(0).astype(int).values
    y_test = test_df["is_malicious"].fillna(0).astype(int).values

    calib_gate = build_usb_doc_gate(
        calib_df,
        min_usb_events=args.min_usb_events,
        min_doc_events=args.min_doc_events,
        min_zscore=args.min_zscore,
    )

    test_gate = build_usb_doc_gate(
        test_df,
        min_usb_events=args.min_usb_events,
        min_doc_events=args.min_doc_events,
        min_zscore=args.min_zscore,
    )

    model = IsolationForest(
        n_estimators=args.n_estimators,
        contamination=args.contamination,
        random_state=args.random_state,
        n_jobs=-1,
    )
    model.fit(X_train)

    calib_scores = -model.score_samples(X_calib)
    threshold, calib_stats = fit_threshold_from_calib(
        calib_scores,
        y_calib,
        min_percentile=args.min_percentile,
        max_percentile=args.max_percentile,
    )
    raw_calib_pred = (calib_scores >= threshold).astype(int)
    calib_pred = (raw_calib_pred & calib_gate).astype(int)

    calib_stats = {
        "precision": float(precision_score(y_calib, calib_pred, zero_division=0)),
        "recall": float(recall_score(y_calib, calib_pred, zero_division=0)),
        "f1": float(f1_score(y_calib, calib_pred, zero_division=0)),
        "percentile": float(calib_stats["percentile"]),
        "n_flagged": int(calib_pred.sum()),
        "n_gate_pass": int(calib_gate.sum()),
    }

    
    logger.info(
        "usb/doc threshold on calib: percentile=%.2f threshold=%.6f precision=%.3f recall=%.3f f1=%.3f flagged=%d",
        calib_stats["percentile"], threshold, calib_stats["precision"], calib_stats["recall"], calib_stats["f1"], calib_stats["n_flagged"]
    )

    test_scores = -model.score_samples(X_test)
    raw_test_pred = (test_scores >= threshold).astype(int)
    test_pred = (raw_test_pred & test_gate).astype(int)
    test_precision = precision_score(y_test, test_pred, zero_division=0)
    test_recall = recall_score(y_test, test_pred, zero_division=0)
    test_f1 = f1_score(y_test, test_pred, zero_division=0)
    logger.info(
        "usb/doc test: precision=%.3f recall=%.3f f1=%.3f (n_malicious=%d, n_flagged=%d)",
        test_precision, test_recall, test_f1, int(y_test.sum()), int(test_pred.sum())
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, models_dir / "usb_doc_iforest.joblib")
    with open(models_dir / "usb_doc_iforest_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_columns": feature_cols,
                "threshold": threshold,
                "contamination": args.contamination,
                "n_estimators": args.n_estimators,
                "random_state": args.random_state,
                "calib": calib_stats,
                "test": {
                    "precision": float(test_precision),
                    "recall": float(test_recall),
                    "f1": float(test_f1),
                    "n_flagged": int(test_pred.sum()),
                    "n_malicious": int(y_test.sum()),
                },
                "gating": {
                    "min_usb_events": args.min_usb_events,
                    "min_doc_events": args.min_doc_events,
                    "min_zscore": args.min_zscore,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    eval_df = test_df[[c for c in ["user", "day", "is_malicious", "scenario_labels"] if c in test_df.columns]].copy()
    eval_df["usb_doc_score"] = test_scores
    eval_df["usb_doc_pred_raw"] = raw_test_pred
    eval_df["usb_doc_gate"] = test_gate
    eval_df["usb_doc_pred"] = test_pred
    eval_df.to_csv(reports_dir / "usb_doc_detector_test.csv", index=False)
    eval_df.to_csv(reports_dir / "usb_doc_detector_test.csv", index=False)


if __name__ == "__main__":
    main()