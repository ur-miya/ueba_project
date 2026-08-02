# EDA: CERT Insider Threat Dataset (r4.2)
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "eda.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("eda")

INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "r4.2"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)


def load_logs() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Загрузка логов из parquet")
    logon_path = INTERIM_DIR / "logon.parquet"
    device_path = INTERIM_DIR / "device.parquet"

    if not logon_path.exists() or not device_path.exists():
        logger.error(
            "Не найдены parquet-файлы. Запустить:\n"
            "  python -m src.data.load_logs --files logon,device,file,email,psychometric"
        )
        sys.exit(1)

    logon = pd.read_parquet(logon_path)
    device = pd.read_parquet(device_path)

    logger.info("logon: %s", logon.shape)
    logger.info("device: %s", device.shape)
    logger.info("Первые строки logon:\n%s", logon.head())

    return logon, device


def overview(logon: pd.DataFrame) -> None:
    logger.info("Общая структура")
    logger.info("Период logon: %s - %s", logon["date"].min(), logon["date"].max())
    logger.info("Уникальных пользователей: %d", logon["user"].nunique())
    logger.info("Уникальных ПК: %d", logon["pc"].nunique())
    logger.info("Распределение activity:\n%s", logon["activity"].value_counts())


def time_distribution(logon: pd.DataFrame) -> None:
    logger.info("Активность по времени суток и дням недели")
    logon["hour"] = logon["date"].dt.hour
    logon["weekday"] = logon["date"].dt.day_name()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    sns.countplot(data=logon, x="hour", ax=axes[0])
    axes[0].set_title("Распределение логонов по часам")

    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sns.countplot(data=logon, x="weekday", order=order, ax=axes[1])
    axes[1].set_title("Распределение логонов по дням недели")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    out_path = FIGURES_DIR / "logon_time_distribution.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("График сохранен в %s", out_path)


def device_usage(device: pd.DataFrame) -> None:
    logger.info("Использование USB-устройств")
    device_per_user = device.groupby("user").size().sort_values(ascending=False)
    logger.info("Статистика по пользователям:\n%s", device_per_user.describe())

    fig, ax = plt.subplots(figsize=(10, 4))
    device_per_user.head(30).plot(kind="bar", ax=ax)
    ax.set_title("Топ-30 пользователей по числу USB-событий")
    plt.tight_layout()
    out_path = FIGURES_DIR / "device_usage_top30.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("График сохранен в %s", out_path)


def daily_outliers(logon: pd.DataFrame) -> pd.DataFrame:
    logger.info("Число событий на пользователя в день (выбросы)")
    logon["day"] = logon["date"].dt.date
    daily_counts = logon.groupby(["user", "day"]).size().reset_index(name="n_events")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(daily_counts["n_events"], bins=50, ax=ax)
    ax.set_title("Распределение числа логон-событий на пользователя в день")
    plt.tight_layout()
    out_path = FIGURES_DIR / "daily_events_distribution.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("График сохранен в %s", out_path)

    top10 = daily_counts.sort_values("n_events", ascending=False).head(10)
    logger.info("Топ-10 пользователь-день по числу событий:\n%s", top10)
    return daily_counts


def answers_check() -> None:
    logger.info("Сверка с ground-truth разметкой (answers/)")
    answers_dir = PROJECT_ROOT / "data" / "raw" / "answers"
    if answers_dir.exists():
        files = [f for f in sorted(answers_dir.rglob("*")) if f.is_file()]
        for f in files:
            logger.info("  %s", f.relative_to(answers_dir))
        if not files:
            logger.warning("Каталог answers/ пуст")
    else:
        logger.warning(
            "Каталог answers/ не найден. Распаковать answers.tar.bz2 в data/raw/answers/"
        )


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    logon, device = load_logs()
    overview(logon)
    time_distribution(logon)
    device_usage(device)
    daily_outliers(logon)
    answers_check()

    logger.info("EDA завершён. Графики сохранены в %s", FIGURES_DIR)


if __name__ == "__main__":
    main()