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
        logging.FileHandler(PROJECT_ROOT / "logs" / "build_session_features.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("build_session_features")

WORK_START_HOUR = 8
WORK_END_HOUR = 18
SESSION_GAP_HOURS = 12
DOC_FILE_EXTS = [".doc", ".docx", ".xls", ".xlsx", ".pdf", ".ppt", ".pptx", ".txt", ".csv"]
SUSPICIOUS_FILE_EXTS = [".zip", ".rar", ".7z", ".exe"]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def has_ext(name: str, exts: list[str]) -> bool:
    name = str(name).lower()
    return any(name.endswith(ext) for ext in exts)


def build_user_sessions(logon_df: pd.DataFrame) -> pd.DataFrame:
    logon_df = logon_df.dropna(subset=["date", "user"]).copy()
    logon_df["activity_l"] = logon_df["activity"].astype(str).str.lower()
    logon_df["is_logon"] = logon_df["activity_l"].str.contains("logon", na=False)
    logon_df["is_logoff"] = logon_df["activity_l"].str.contains("logoff", na=False)
    logon_df = logon_df.sort_values(["user", "pc", "date"]).copy()

    sessions = []

    for (user, pc), g in logon_df.groupby(["user", "pc"], sort=False):
        current_start = None
        current_events = []

        for row in g.itertuples(index=False):
            ts = row.date
            is_logon = bool(row.is_logon)
            is_logoff = bool(row.is_logoff)

            if current_start is None:
                current_start = ts
                current_events = [row]
                if is_logoff:
                    sessions.append(
                        {
                            "user": user,
                            "pc": pc,
                            "session_start": current_start,
                            "session_end": ts,
                            "session_event_count": len(current_events),
                        }
                    )
                    current_start = None
                    current_events = []
                continue

            gap_hours = (ts - current_events[-1].date).total_seconds() / 3600.0
            if gap_hours > SESSION_GAP_HOURS:
                sessions.append(
                    {
                        "user": user,
                        "pc": pc,
                        "session_start": current_start,
                        "session_end": current_events[-1].date,
                        "session_event_count": len(current_events),
                    }
                )
                current_start = ts
                current_events = [row]
                if is_logoff:
                    sessions.append(
                        {
                            "user": user,
                            "pc": pc,
                            "session_start": current_start,
                            "session_end": ts,
                            "session_event_count": len(current_events),
                        }
                    )
                    current_start = None
                    current_events = []
                continue

            current_events.append(row)
            if is_logoff:
                sessions.append(
                    {
                        "user": user,
                        "pc": pc,
                        "session_start": current_start,
                        "session_end": ts,
                        "session_event_count": len(current_events),
                    }
                )
                current_start = None
                current_events = []

        if current_start is not None and current_events:
            sessions.append(
                {
                    "user": user,
                    "pc": pc,
                    "session_start": current_start,
                    "session_end": current_events[-1].date,
                    "session_event_count": len(current_events),
                }
            )

    sess = pd.DataFrame(sessions)
    if sess.empty:
        return sess

    sess["session_duration_minutes"] = (
        (sess["session_end"] - sess["session_start"]).dt.total_seconds() / 60.0
    ).clip(lower=0)
    sess["day"] = sess["session_start"].dt.date
    sess["start_hour"] = sess["session_start"].dt.hour
    sess["end_hour"] = sess["session_end"].dt.hour
    sess["is_after_hours_session"] = ~sess["start_hour"].between(WORK_START_HOUR, WORK_END_HOUR - 1)
    sess["is_weekend_session"] = sess["session_start"].dt.weekday >= 5
    return sess


def attach_event_counts_to_sessions(
    sessions: pd.DataFrame,
    event_df: pd.DataFrame,
    value_name: str,
    doc_filename_col: str | None = None,
) -> pd.DataFrame:
    if sessions.empty:
        return sessions

    result = sessions.copy()
    result[value_name] = 0

    if event_df.empty:
        if doc_filename_col is not None:
            result[f"{value_name}_doc"] = 0
            result[f"{value_name}_suspicious"] = 0
        return result

    event_df = event_df.dropna(subset=["date", "user"]).copy()
    if event_df.empty:
        if doc_filename_col is not None:
            result[f"{value_name}_doc"] = 0
            result[f"{value_name}_suspicious"] = 0
        return result

    event_df = event_df.sort_values(["user", "date"]).copy()
    result = result.sort_values(["user", "session_start"]).copy()

    counts = []
    doc_counts = []
    susp_counts = []

    grouped_events = {u: g for u, g in event_df.groupby("user", sort=False)}

    for row in result.itertuples(index=False):
        user_events = grouped_events.get(row.user)
        if user_events is None or user_events.empty:
            counts.append(0)
            if doc_filename_col is not None:
                doc_counts.append(0)
                susp_counts.append(0)
            continue

        sub = user_events[(user_events["date"] >= row.session_start) & (user_events["date"] <= row.session_end)]
        counts.append(int(len(sub)))

        if doc_filename_col is not None:
            if doc_filename_col in sub.columns and not sub.empty:
                filenames = sub[doc_filename_col].fillna("").astype(str)

                doc_mask = filenames.map(lambda x: has_ext(x, DOC_FILE_EXTS)).astype("int64")
                susp_mask = filenames.map(lambda x: has_ext(x, SUSPICIOUS_FILE_EXTS)).astype("int64")

                doc_counts.append(int(doc_mask.sum()))
                susp_counts.append(int(susp_mask.sum()))
            else:
                doc_counts.append(0)
                susp_counts.append(0)

    result[value_name] = counts
    if doc_filename_col is not None:
        result[f"{value_name}_doc"] = doc_counts
        result[f"{value_name}_suspicious"] = susp_counts

    return result


def build_session_daily_features(interim_dir: Path, out_path: Path) -> None:
    logger.info("Загрузка logon/device/file parquet для session-based признаков")
    logon_df = pd.read_parquet(interim_dir / "logon.parquet")
    device_df = pd.read_parquet(interim_dir / "device.parquet") if (interim_dir / "device.parquet").exists() else pd.DataFrame()
    file_df = pd.read_parquet(interim_dir / "file.parquet") if (interim_dir / "file.parquet").exists() else pd.DataFrame()

    sessions = build_user_sessions(logon_df)
    if sessions.empty:
        logger.warning("Не удалось построить сессии")
        return

    logger.info("Построено %d session rows", len(sessions))

    if not device_df.empty:
        device_df = device_df.dropna(subset=["date", "user"]).copy()
        device_df["activity_l"] = device_df["activity"].astype(str).str.lower()
        device_df["is_connect"] = device_df["activity_l"].str.contains("connect", na=False)
        device_connect_df = device_df[device_df["is_connect"]].copy()
    else:
        device_connect_df = pd.DataFrame()

    sessions = attach_event_counts_to_sessions(sessions, device_connect_df, "session_usb_connects")
    sessions = attach_event_counts_to_sessions(sessions, file_df, "session_file_events", doc_filename_col="filename")

    sessions["session_usb_and_file_flag"] = (
        (sessions["session_usb_connects"] > 0) & (sessions["session_file_events"] > 0)
    ).astype(int)
    sessions["session_usb_doc_flag"] = (
        (sessions["session_usb_connects"] > 0) & (sessions["session_file_events_doc"] > 0)
    ).astype(int)
    sessions["session_usb_suspicious_flag"] = (
        (sessions["session_usb_connects"] > 0) & (sessions["session_file_events_suspicious"] > 0)
    ).astype(int)

    daily = sessions.groupby(["user", "day"]).agg(
        sess_n_sessions=("pc", "count"),
        sess_n_unique_pc=("pc", "nunique"),
        sess_total_duration_minutes=("session_duration_minutes", "sum"),
        sess_max_duration_minutes=("session_duration_minutes", "max"),
        sess_mean_duration_minutes=("session_duration_minutes", "mean"),
        sess_n_after_hours=("is_after_hours_session", "sum"),
        sess_n_weekend=("is_weekend_session", "sum"),
        sess_total_logon_events=("session_event_count", "sum"),
        sess_total_usb_connects=("session_usb_connects", "sum"),
        sess_max_usb_connects=("session_usb_connects", "max"),
        sess_total_file_events=("session_file_events", "sum"),
        sess_total_file_doc_events=("session_file_events_doc", "sum"),
        sess_total_file_suspicious_events=("session_file_events_suspicious", "sum"),
        sess_n_usb_and_file=("session_usb_and_file_flag", "sum"),
        sess_n_usb_doc=("session_usb_doc_flag", "sum"),
        sess_n_usb_suspicious=("session_usb_suspicious_flag", "sum"),
    ).reset_index()

    daily["sess_after_hours_ratio"] = daily["sess_n_after_hours"] / daily["sess_n_sessions"].clip(lower=1)
    daily["sess_weekend_ratio"] = daily["sess_n_weekend"] / daily["sess_n_sessions"].clip(lower=1)
    daily["sess_usb_per_session"] = daily["sess_total_usb_connects"] / daily["sess_n_sessions"].clip(lower=1)
    daily["sess_file_per_session"] = daily["sess_total_file_events"] / daily["sess_n_sessions"].clip(lower=1)
    daily["sess_usb_doc_ratio"] = daily["sess_n_usb_doc"] / daily["sess_n_sessions"].clip(lower=1)
    daily["sess_usb_file_ratio"] = daily["sess_n_usb_and_file"] / daily["sess_n_sessions"].clip(lower=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out_path, index=False)
    logger.info("Сохранено %d строк session-based daily features", len(daily))


def main() -> None:
    config = load_config()
    interim_dir = PROJECT_ROOT / config["paths"]["interim_dir"]
    out_path = interim_dir / "session_daily_features.parquet"
    build_session_daily_features(interim_dir, out_path)


if __name__ == "__main__":
    main()