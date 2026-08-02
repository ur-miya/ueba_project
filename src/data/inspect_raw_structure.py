from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "inspect_raw_structure.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("inspect_raw_structure")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def count_lines_fast(path: Path) -> int:
    count = 0
    with open(path, "rb") as f:
        for _ in f:
            count += 1
    return count - 1


def inspect_csv(path: Path) -> dict:
    size_mb = path.stat().st_size / 1e6
    header_df = pd.read_csv(path, nrows=5)
    n_rows = count_lines_fast(path)
    return {
        "file": path.name,
        "size_mb": round(size_mb, 2),
        "n_rows": n_rows,
        "n_cols": header_df.shape[1],
        "columns": list(header_df.columns),
        "sample": header_df,
    }


def main() -> None:
    config = load_config()
    raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"]
    dataset_dir = raw_dir / "r4.2"

    if not dataset_dir.exists():
        logger.error(
            "Каталог %s не найден. Нужно скачать и распаковать r4.2.tar.bz2.",
            dataset_dir,
        )
        return

    csv_files = sorted(dataset_dir.rglob("*.csv"))
    if not csv_files:
        logger.error("CSV-файлы не найдены в %s", dataset_dir)
        return

    summary_rows = []
    for csv_path in csv_files:
        logger.info("Анализ файла: %s", csv_path.name)
        try:
            info = inspect_csv(csv_path)
        except Exception as e:
            logger.warning("Не удалось прочитать %s: %s", csv_path.name, e)
            continue
        logger.info(
            "  размер=%.2f МБ, строк=%d, колонок=%d, колонки=%s",
            info["size_mb"], info["n_rows"], info["n_cols"], info["columns"],
        )
        summary_rows.append(
            {
                "file": info["file"],
                "size_mb": info["size_mb"],
                "n_rows": info["n_rows"],
                "n_cols": info["n_cols"],
                "columns": ", ".join(info["columns"]),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    out_path = PROJECT_ROOT / "data" / "interim" / "raw_structure_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    logger.info("Summary сохранено в %s", out_path)


if __name__ == "__main__":
    main()
