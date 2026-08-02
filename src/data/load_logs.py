from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "load_logs.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("load_logs")

DATE_COLUMNS = {
    "logon.csv": ["date"],
    "device.csv": ["date"],
    "email.csv": ["date"],
    "file.csv": ["date"],
}

TEXT_COLUMNS = {
    "logon.csv": ["id", "user", "pc", "activity"],
    "device.csv": ["id", "user", "pc", "activity"],
    "email.csv": ["id", "user", "pc", "to", "cc", "bcc", "from", "activity", "content"],
    "file.csv": ["id", "user", "pc", "filename", "activity"],
    "psychometric.csv": ["user_id"],
}

NUMERIC_COLUMNS = {
    "email.csv": ["size", "attachments"],
    "file.csv": ["size"],
}

DEFAULT_CHUNKSIZE = 500_000


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_chunk(chunk: pd.DataFrame, csv_name: str) -> pd.DataFrame:
    chunk = chunk.copy()

    for col in DATE_COLUMNS.get(csv_name, []):
        if col in chunk.columns:
            chunk[col] = pd.to_datetime(chunk[col], errors="coerce")

    for col in TEXT_COLUMNS.get(csv_name, []):
        if col in chunk.columns:
            chunk[col] = chunk[col].astype(str).str.strip()

    for col in NUMERIC_COLUMNS.get(csv_name, []):
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

    return chunk


def convert_csv_to_parquet(
    csv_path: Path,
    out_path: Path,
    chunksize: int = DEFAULT_CHUNKSIZE,
    nrows: Optional[int] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = []
    total_read = 0
    reader = pd.read_csv(csv_path, chunksize=chunksize, low_memory=False)

    for chunk in tqdm(reader, desc=f"Чтение {csv_path.name}"):
        chunk = normalize_chunk(chunk, csv_path.name)
        chunks.append(chunk)
        total_read += len(chunk)
        if nrows is not None and total_read >= nrows:
            break

    if not chunks:
        logger.warning("Файл пустой или не прочитан: %s", csv_path)
        return

    df = pd.concat(chunks, ignore_index=True)
    if nrows is not None:
        df = df.head(nrows)

    df.to_parquet(out_path, index=False)
    logger.info("Сохранено %d строк - %s (%.2f МБ)", len(df), out_path, out_path.stat().st_size / 1e6)


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация csv в parquet")
    parser.add_argument(
        "--files",
        type=str,
        default="logon,device,email,file,psychometric",
        help="Список файлов без .csv через запятую",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Ограничить число строк на файл (для теста --nrows 100000)",
    )
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE)
    args = parser.parse_args()

    config = load_config()
    raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"] / "r4.2"
    interim_dir = PROJECT_ROOT / config["paths"]["interim_dir"]

    names = [n.strip() for n in args.files.split(",") if n.strip()]

    for name in names:
        csv_path = raw_dir / f"{name}.csv"
        if not csv_path.exists():
            logger.warning("Файл не найден, пропуск: %s", csv_path)
            continue
        out_path = interim_dir / f"{name}.parquet"
        if out_path.exists():
            logger.info("Уже сконвертирован, пропуск: %s", out_path)
            continue
        logger.info("Конвертация %s ...", csv_path.name)
        convert_csv_to_parquet(csv_path, out_path, chunksize=args.chunksize, nrows=args.nrows)

    logger.info("Parquet-файлы сохранены в: %s", interim_dir)


if __name__ == "__main__":
    main()
