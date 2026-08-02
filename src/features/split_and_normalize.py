from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "split_and_normalize.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("split_and_normalize")

NON_FEATURE_COLS = {"user", "day", "is_malicious", "scenarios", "scenario_labels"}


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[c])]


def time_based_split(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    stream_frac: float,
    calib_frac: float = 0.10,
) -> dict[str, pd.DataFrame]:
    df = df.sort_values("day").reset_index(drop=True)
    unique_days = sorted(df["day"].unique())
    n_days = len(unique_days)

    train_end_idx = int(n_days * train_frac)
    val_end_idx = int(n_days * (train_frac + val_frac))
    calib_end_idx = int(n_days * (train_frac + val_frac + calib_frac))
    stream_start_idx = int(n_days * (1 - stream_frac))

    train_days = set(unique_days[:train_end_idx])
    val_days = set(unique_days[train_end_idx:val_end_idx])
    calib_days = set(unique_days[val_end_idx:calib_end_idx])
    test_days = set(unique_days[calib_end_idx:])
    stream_days = set(unique_days[stream_start_idx:])

    train_df = df[df["day"].isin(train_days) & (df["is_malicious"] == 0)].copy()
    val_df = df[df["day"].isin(val_days) & (df["is_malicious"] == 0)].copy()
    calib_df = df[df["day"].isin(calib_days)].copy()
    test_df = df[df["day"].isin(test_days)].copy()
    stream_df = df[df["day"].isin(stream_days)].copy()

    logger.info(
        "Диапазоны дат: train=[%s..%s] val=[%s..%s] calib=[%s..%s] test=[%s..%s]",
        min(train_days) if train_days else None, max(train_days) if train_days else None,
        min(val_days) if val_days else None, max(val_days) if val_days else None,
        min(calib_days) if calib_days else None, max(calib_days) if calib_days else None,
        min(test_days) if test_days else None, max(test_days) if test_days else None,
    )

    return {
        "train": train_df,
        "val": val_df,
        "calib": calib_df,
        "test": test_df,
        "stream_sim": stream_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Временное разбиение и нормализация признаков")
    parser.add_argument("--train-frac", type=float, default=0.60)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--stream-frac", type=float, default=0.20,
                         help="Доля дней с конца периода для stream_sim")
    parser.add_argument("--calib-frac", type=float, default=0.10,
                    help="Доля периода после val для калибровки порога")
    args = parser.parse_args()

    config = load_config()
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    stream_dir = PROJECT_ROOT / config["paths"]["stream_sim_dir"]
    models_dir = PROJECT_ROOT / config["paths"]["models_dir"]

    features_path = processed_dir / "user_day_features.parquet"
    if not features_path.exists():
        logger.error("Не найден %s. Запустить src.features.build_features", features_path)
        return

    df = pd.read_parquet(features_path)
    logger.info("Таблица признаков: %s", df.shape)

    import numpy as np

    feature_cols = get_feature_columns(df)
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], 0.0)
    df[feature_cols] = df[feature_cols].fillna(0.0)

    logger.info(
        "В пространстве признаков: NaN=%d, inf=%d",
        int(df[feature_cols].isna().sum().sum()),
        int(np.isinf(df[feature_cols].to_numpy(dtype=float)).sum()),
    )


    splits = time_based_split(
        df,
        args.train_frac,
        args.val_frac,
        args.stream_frac,
        args.calib_frac,
    )
    feature_cols = get_feature_columns(df)
    logger.info("Числовых признаков: %d - %s", len(feature_cols), feature_cols)

    scaler = StandardScaler()
    scaler.fit(splits["train"][feature_cols])

    for split_name, split_df in splits.items():
        split_df = split_df.copy()
        split_df[feature_cols] = scaler.transform(split_df[feature_cols])

        if split_name == "stream_sim":
            out_path = stream_dir / "stream_sim.parquet"
            stream_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_path = processed_dir / f"{split_name}.parquet"

        split_df.to_parquet(out_path, index=False)
        logger.info(
            "%s: %d строк, malicious=%d - %s",
            split_name, len(split_df), int(split_df["is_malicious"].sum()), out_path,
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = models_dir / "scaler.joblib"
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols}, scaler_path)
    logger.info("Сохранён scaler и список признаков: %s", scaler_path)


if __name__ == "__main__":
    main()