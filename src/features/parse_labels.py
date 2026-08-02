from __future__ import annotations

import csv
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
        logging.FileHandler(PROJECT_ROOT / "logs" / "parse_labels.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("parse_labels")

SCENARIO_LABELS = {
    "r4.2-1": "Кража данных перед увольнением / утечка через внешний ресурс",
    "r4.2-2": "Подготовка к переходу к конкуренту / кража данных на съёмный носитель",
    "r4.2-3": "Злоупотребление привилегиями администратора / компрометация чужой учётной записи",
}

DATE_COL_CANDIDATES = ["date", "timestamp", "time"]
USER_COL_CANDIDATES = ["user", "user_id", "userid"]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_col_index(header: list[str], candidates: list[str]) -> int | None:
    lower_header = [h.strip().lower() for h in header]
    for cand in candidates:
        if cand in lower_header:
            return lower_header.index(cand)
    return None


def parse_user_csv_old(csv_path: Path) -> list[dict]:
    fallback_user = csv_path.stem.split("-")[-1]
    records: list[dict] = []

    with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return records

        date_idx = find_col_index(header, DATE_COL_CANDIDATES)
        user_idx = find_col_index(header, USER_COL_CANDIDATES)

        if date_idx is None:
            date_idx = 1

        for row in reader:
            if len(row) <= date_idx:
                continue
            raw_date = row[date_idx].strip()
            parsed_date = pd.to_datetime(raw_date, errors="coerce")
            if pd.isna(parsed_date):
                continue

            if user_idx is not None and len(row) > user_idx and row[user_idx].strip():
                user = row[user_idx].strip()
            else:
                user = fallback_user

            records.append({"user": user, "day": parsed_date.date()})

    return records

def parse_user_csv(csv_path: Path) -> list[dict]:
    fallback_user = csv_path.stem.split("-")[-1]
    records: list[dict] = []

    with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return records

    header = rows[0]
    has_header = any(h.lower() in DATE_COL_CANDIDATES + USER_COL_CANDIDATES for h in header)

    if has_header:
        date_idx = find_col_index(header, DATE_COL_CANDIDATES)
        user_idx = find_col_index(header, USER_COL_CANDIDATES)
        if date_idx is None:
            date_idx = 1 
        data_rows = rows[1:]
    else:
        date_idx = 2
        user_idx = 3
        data_rows = rows

    for row in data_rows:
        if len(row) <= date_idx:
            continue
        raw_date = row[date_idx].strip()
        parsed_date = pd.to_datetime(raw_date, format="%m/%d/%Y %H:%M:%S", errors="coerce")
        if pd.isna(parsed_date):
            continue

        if user_idx is not None and len(row) > user_idx and row[user_idx].strip():
            user = row[user_idx].strip()
        else:
            user = fallback_user

        records.append({"user": user, "day": parsed_date.date()})

    return records


def parse_scenario_dir(scenario_dir: Path, scenario_id: str) -> pd.DataFrame:
    rows = []
    csv_files = sorted(scenario_dir.glob("*.csv"))
    logger.info("Сценарий %s: найдено %d файлов пользователей", scenario_id, len(csv_files))

    for csv_path in csv_files:
        try:
            records = parse_user_csv(csv_path)
        except Exception as e:
            logger.warning("Не удалось прочитать %s: %s", csv_path.name, e)
            continue

        if not records:
            logger.warning("Файл %s: не удалось извлечь ни одной записи с датой/пользователем", csv_path.name)
            continue

        df = pd.DataFrame(records)
        df["scenario"] = scenario_id
        df["scenario_label"] = SCENARIO_LABELS.get(scenario_id, "Неизвестный сценарий")
        rows.append(df)

    if not rows:
        return pd.DataFrame(columns=["user", "day", "scenario", "scenario_label"])

    return pd.concat(rows, ignore_index=True)


def main() -> None:
    config = load_config()
    answers_dir = PROJECT_ROOT / config["paths"]["raw_dir"] / "answers" / "answers"
    if not answers_dir.exists():
        answers_dir = PROJECT_ROOT / config["paths"]["raw_dir"] / "answers"

    scenario_dirs = {
        "r4.2-1": answers_dir / "r4.2-1",
        "r4.2-2": answers_dir / "r4.2-2",
        "r4.2-3": answers_dir / "r4.2-3",
    }

    all_labels = []
    for scenario_id, scenario_dir in scenario_dirs.items():
        if not scenario_dir.exists():
            logger.error("Не найдена папка сценария: %s", scenario_dir)
            continue
        scenario_df = parse_scenario_dir(scenario_dir, scenario_id)
        all_labels.append(scenario_df)

    if not all_labels:
        logger.error("Не удалось собрать ни одного сценария. Проверить answers/.")
        return

    labels = pd.concat(all_labels, ignore_index=True)
    labels = labels.drop_duplicates(subset=["user", "day", "scenario"])

    if labels.empty:
        logger.error("Разметка пуста. Проверить формат файлов в answers/.")
        return

    day_level = (
        labels.groupby(["user", "day"])
        .agg(
            scenarios=("scenario", lambda s: ",".join(sorted(set(s)))),
            scenario_labels=("scenario_label", lambda s: " | ".join(sorted(set(s)))),
        )
        .reset_index()
    )
    day_level["is_malicious"] = 1

    out_dir = PROJECT_ROOT / config["paths"]["interim_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "insider_labels.csv"
    day_level.to_csv(out_path, index=False)

    logger.info("Уникальных пользователей: %d", labels["user"].nunique())
    logger.info("Всего размеченных пользователь-дней: %d", len(day_level))
    logger.info("Разметка по сценариям:\n%s", labels.groupby("scenario")["user"].nunique())
    logger.info("Сохранено в %s", out_path)


if __name__ == "__main__":
    main()