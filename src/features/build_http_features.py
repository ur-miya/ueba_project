from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import pandas as pd
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "build_http_features.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("build_http_features")

DEFAULT_CHUNKSIZE = 1_000_000
WORK_START_HOUR = 8
WORK_END_HOUR = 18

SUSPICIOUS_DOMAIN_KEYWORDS = {
    "wikileaks": ["wikileaks"],
    "jobsearch": ["indeed", "monster", "careerbuilder", "linkedin", "job", "resume", "cv"],
    "keylogger": ["keylogger", "refog", "relytec", "spytech", "spector", "monitor", "surveillance"],
    "filesharing": ["dropbox", "megaupload", "mediafire", "rapidshare", "sendspace", "box", "drive.google"],
}

SUSPICIOUS_URL_TERMS = {
    "upload": ["upload", "post", "submit", "attach"],
    "archive_or_exe": [".zip", ".rar", ".7z", ".exe"],
    "job_terms": ["job", "career", "resume", "cv", "salary"],
    "keylogger_terms": ["keylogger", "keystroke", "monitor", "surveillance", "password", "stealth"],
}


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_domain(url: str) -> str:
    try:
        netloc = urlparse(str(url)).netloc.lower()
        return netloc if netloc else str(url).lower()
    except Exception:
        return "unknown"


def contains_any(text: str, keywords: list[str]) -> bool:
    text = str(text).lower()
    return any(k in text for k in keywords)


class HttpAggregator:
    def __init__(self) -> None:
        self.n_requests = defaultdict(int)
        self.n_after_hours = defaultdict(int)
        self.n_weekend = defaultdict(int)
        self.unique_urls = defaultdict(set)
        self.unique_domains = defaultdict(set)
        self.unique_pcs = defaultdict(set)

        self.n_wikileaks = defaultdict(int)
        self.n_jobsearch = defaultdict(int)
        self.n_keylogger = defaultdict(int)
        self.n_filesharing = defaultdict(int)
        self.n_upload_terms = defaultdict(int)
        self.n_archive_or_exe = defaultdict(int)
        self.n_job_terms = defaultdict(int)
        self.n_keylogger_terms = defaultdict(int)
        self.max_requests_single_domain = defaultdict(int)

    def update(self, chunk: pd.DataFrame) -> None:
        chunk = chunk.copy()
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk.dropna(subset=["date", "user"])
        if chunk.empty:
            return

        chunk["day"] = chunk["date"].dt.date
        chunk["hour"] = chunk["date"].dt.hour
        chunk["weekday"] = chunk["date"].dt.weekday
        chunk["url"] = chunk["url"].astype(str).str.strip()
        chunk["domain"] = chunk["url"].map(extract_domain)
        chunk["url_l"] = chunk["url"].str.lower()
        chunk["domain_l"] = chunk["domain"].str.lower()
        chunk["is_after_hours"] = ~chunk["hour"].between(WORK_START_HOUR, WORK_END_HOUR - 1)
        chunk["is_weekend"] = chunk["weekday"] >= 5

        chunk["is_wikileaks"] = chunk["domain_l"].map(lambda x: contains_any(x, SUSPICIOUS_DOMAIN_KEYWORDS["wikileaks"]))
        chunk["is_jobsearch"] = chunk["domain_l"].map(lambda x: contains_any(x, SUSPICIOUS_DOMAIN_KEYWORDS["jobsearch"])) | chunk["url_l"].map(lambda x: contains_any(x, SUSPICIOUS_URL_TERMS["job_terms"]))
        chunk["is_keylogger"] = chunk["domain_l"].map(lambda x: contains_any(x, SUSPICIOUS_DOMAIN_KEYWORDS["keylogger"])) | chunk["url_l"].map(lambda x: contains_any(x, SUSPICIOUS_URL_TERMS["keylogger_terms"]))
        chunk["is_filesharing"] = chunk["domain_l"].map(lambda x: contains_any(x, SUSPICIOUS_DOMAIN_KEYWORDS["filesharing"]))
        chunk["has_upload_terms"] = chunk["url_l"].map(lambda x: contains_any(x, SUSPICIOUS_URL_TERMS["upload"]))
        chunk["has_archive_or_exe"] = chunk["url_l"].map(lambda x: contains_any(x, SUSPICIOUS_URL_TERMS["archive_or_exe"]))

        for (user, day), group in chunk.groupby(["user", "day"]):
            key = (user, day)
            self.n_requests[key] += len(group)
            self.n_after_hours[key] += int(group["is_after_hours"].sum())
            self.n_weekend[key] += int(group["is_weekend"].sum())
            self.unique_urls[key].update(group["url"].unique())
            self.unique_domains[key].update(group["domain_l"].unique())
            self.unique_pcs[key].update(group["pc"].astype(str).unique())

            domain_counts = group["domain_l"].value_counts()
            current_max = int(domain_counts.iloc[0]) if not domain_counts.empty else 0
            self.max_requests_single_domain[key] = max(self.max_requests_single_domain[key], current_max)

            self.n_wikileaks[key] += int(group["is_wikileaks"].sum())
            self.n_jobsearch[key] += int(group["is_jobsearch"].sum())
            self.n_keylogger[key] += int(group["is_keylogger"].sum())
            self.n_filesharing[key] += int(group["is_filesharing"].sum())
            self.n_upload_terms[key] += int(group["has_upload_terms"].sum())
            self.n_archive_or_exe[key] += int(group["has_archive_or_exe"].sum())
            self.n_job_terms[key] += int(group["is_jobsearch"].sum())
            self.n_keylogger_terms[key] += int(group["is_keylogger"].sum())

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for key in self.n_requests:
            user, day = key
            n_requests = self.n_requests[key]
            suspicious_total = (
                self.n_wikileaks[key]
                + self.n_jobsearch[key]
                + self.n_keylogger[key]
                + self.n_filesharing[key]
            )
            rows.append(
                {
                    "user": user,
                    "day": day,
                    "n_requests": n_requests,
                    "n_unique_urls": len(self.unique_urls[key]),
                    "n_unique_domains": len(self.unique_domains[key]),
                    "n_unique_pc": len(self.unique_pcs[key]),
                    "n_after_hours": self.n_after_hours[key],
                    "n_weekend": self.n_weekend[key],
                    "n_wikileaks": self.n_wikileaks[key],
                    "n_jobsearch": self.n_jobsearch[key],
                    "n_keylogger": self.n_keylogger[key],
                    "n_filesharing": self.n_filesharing[key],
                    "n_upload_terms": self.n_upload_terms[key],
                    "n_archive_or_exe": self.n_archive_or_exe[key],
                    "n_job_terms": self.n_job_terms[key],
                    "n_keylogger_terms": self.n_keylogger_terms[key],
                    "max_requests_single_domain": self.max_requests_single_domain[key],
                    "after_hours_ratio": self.n_after_hours[key] / n_requests if n_requests else 0.0,
                    "weekend_ratio": self.n_weekend[key] / n_requests if n_requests else 0.0,
                    "suspicious_http_ratio": suspicious_total / n_requests if n_requests else 0.0,
                }
            )
        return pd.DataFrame(rows)


def build_http_features(
    csv_path: Path,
    out_path: Path,
    chunksize: int = DEFAULT_CHUNKSIZE,
    nrows: Optional[int] = None,
) -> None:
    usecols = ["id", "date", "user", "pc", "url"]
    aggregator = HttpAggregator()
    total_read = 0

    reader = pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False)
    for chunk in tqdm(reader, desc=f"Обработка {csv_path.name}"):
        aggregator.update(chunk)
        total_read += len(chunk)
        if nrows is not None and total_read >= nrows:
            break

    logger.info("Формирование таблицы из %d уникальных (user, day) ...", len(aggregator.n_requests))
    result = aggregator.to_dataframe()

    if result.empty:
        logger.warning("Не найдено данных для агрегации в %s", csv_path)
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path, index=False)
    logger.info("Сохранено %d строк (user, day) - %s (%.2f МБ)", len(result), out_path, out_path.stat().st_size / 1e6)


def main() -> None:
    parser = argparse.ArgumentParser(description="Преобразование http.csv в признаки (user, day)")
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE)
    parser.add_argument("--nrows", type=int, default=None, help="Ограничить число читаемых строк")
    args = parser.parse_args()

    config = load_config()
    raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"] / "r4.2"
    interim_dir = PROJECT_ROOT / config["paths"]["interim_dir"]

    csv_path = raw_dir / "http.csv"
    out_path = interim_dir / "http_daily_features.parquet"

    if not csv_path.exists():
        logger.error("Файл не найден: %s", csv_path)
        return

    build_http_features(csv_path, out_path, chunksize=args.chunksize, nrows=args.nrows)
    logger.info("Признаки http сохранены")


if __name__ == "__main__":
    main()