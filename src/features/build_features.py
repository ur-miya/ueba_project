from __future__ import annotations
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
        logging.FileHandler(PROJECT_ROOT / "logs" / "build_features.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("build_features")

WORK_START_HOUR = 8
WORK_END_HOUR = 18
EMAIL_SUSPICIOUS_TERMS = [
    "leave", "fed up", "complaint", "complaints", "password", "keylogger", "monitor", "surveillance", "irreplaceable",
    "company will suffer", "no gratitude", "job",
]
SUSPICIOUS_FILE_EXTS = [".zip", ".rar", ".7z", ".exe"]
DOC_FILE_EXTS = [".doc", ".docx", ".xls", ".xlsx", ".pdf", ".ppt", ".pptx", ".txt", ".csv"]

def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def count_recipients(val: str) -> int:
    if pd.isna(val) or not str(val).strip():
        return 0
    return len([x for x in str(val).split(";") if x.strip()])

def contains_external_address(val: str) -> bool:
    if pd.isna(val):
        return False
    addresses = [x.strip().lower() for x in str(val).split(";") if x.strip()]
    if not addresses:
        return False
    return any("@dtaa.com" not in a for a in addresses)

def count_terms(text: str, terms: list[str]) -> int:
    text = str(text).lower()
    return sum(int(term in text) for term in terms)

def has_ext(name: str, exts: list[str]) -> bool:
    name = str(name).lower()
    return any(name.endswith(ext) for ext in exts)

def safe_div(a, b):
    a = pd.to_numeric(a, errors="coerce").fillna(0.0).astype(float)
    b = pd.to_numeric(b, errors="coerce").fillna(0.0).astype(float)
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

def build_logon_features(interim_dir: Path) -> pd.DataFrame:
    logger.info("Построение признаков из logon.parquet")
    df = pd.read_parquet(interim_dir / "logon.parquet")
    df = df.dropna(subset=["date", "user"]).copy()
    df["day"] = df["date"].dt.date
    df["hour"] = df["date"].dt.hour
    df["weekday"] = df["date"].dt.weekday
    df["is_after_hours"] = ~df["hour"].between(WORK_START_HOUR, WORK_END_HOUR - 1)
    df["is_weekend"] = df["weekday"] >= 5
    agg = df.groupby(["user", "day"]).agg(
        logon_n_events=("id", "count"),
        logon_n_unique_pc=("pc", "nunique"),
        logon_n_after_hours=("is_after_hours", "sum"),
        logon_n_weekend=("is_weekend", "sum"),
        logon_n_logon=("activity", lambda s: (s.astype(str) == "Logon").sum()),
        logon_n_logoff=("activity", lambda s: (s.astype(str) == "Logoff").sum()),
        logon_first_hour=("hour", "min"),
        logon_last_hour=("hour", "max"),
    ).reset_index()
    agg["logon_after_hours_ratio"] = safe_div(agg["logon_n_after_hours"], agg["logon_n_events"])
    agg["logon_weekend_ratio"] = safe_div(agg["logon_n_weekend"], agg["logon_n_events"])
    agg["logon_span_hours"] = agg["logon_last_hour"] - agg["logon_first_hour"]
    agg["logon_logon_minus_logoff_abs"] = (agg["logon_n_logon"] - agg["logon_n_logoff"]).abs()
    agg["logon_pc_per_event"] = safe_div(agg["logon_n_unique_pc"], agg["logon_n_events"])
    logger.info("logon features: %s", agg.shape)
    return agg

def build_device_features(interim_dir: Path) -> pd.DataFrame:
    logger.info("Построение признаков из device.parquet")
    df = pd.read_parquet(interim_dir / "device.parquet")
    df = df.dropna(subset=["date", "user"]).copy()
    df["day"] = df["date"].dt.date
    df["hour"] = df["date"].dt.hour
    df["weekday"] = df["date"].dt.weekday
    df["is_after_hours"] = ~df["hour"].between(WORK_START_HOUR, WORK_END_HOUR - 1)
    df["is_weekend"] = df["weekday"] >= 5
    df["activity_l"] = df["activity"].astype(str).str.lower()
    df["is_connect"] = df["activity_l"].str.contains("connect", na=False)
    df["is_disconnect"] = df["activity_l"].str.contains("disconnect", na=False)
    df["is_connect_after_hours"] = df["is_connect"] & df["is_after_hours"]
    df["is_connect_weekend"] = df["is_connect"] & df["is_weekend"]
    agg = df.groupby(["user", "day"]).agg(
        device_n_events=("id", "count"),
        device_n_unique_pc=("pc", "nunique"),
        device_n_connect=("is_connect", "sum"),
        device_n_disconnect=("is_disconnect", "sum"),
        device_n_after_hours=("is_after_hours", "sum"),
        device_n_weekend=("is_weekend", "sum"),
        device_n_connect_after_hours=("is_connect_after_hours", "sum"),
        device_n_connect_weekend=("is_connect_weekend", "sum"),
    ).reset_index()
    connect_hours = df[df["is_connect"]].groupby(["user", "day"])["hour"].nunique().reset_index(name="device_usb_hours_with_connect")
    hourly_connect = df[df["is_connect"]].groupby(["user", "day", "hour"]).size().reset_index(name="cnt")
    hourly_burst = hourly_connect.groupby(["user", "day"])["cnt"].max().reset_index(name="device_usb_connect_burst_max")
    agg = agg.merge(connect_hours, on=["user", "day"], how="left")
    agg = agg.merge(hourly_burst, on=["user", "day"], how="left")
    agg["device_after_hours_ratio"] = safe_div(agg["device_n_after_hours"], agg["device_n_events"])
    agg["device_connect_disconnect_gap"] = (agg["device_n_connect"] - agg["device_n_disconnect"]).abs()
    agg["device_usb_burst_flag"] = (agg["device_n_connect"] >= 3).astype(int)
    agg["device_connect_after_hours_ratio"] = safe_div(agg["device_n_connect_after_hours"], agg["device_n_connect"])
    agg["device_connect_weekend_ratio"] = safe_div(agg["device_n_connect_weekend"], agg["device_n_connect"])
    agg["device_connect_per_event"] = safe_div(agg["device_n_connect"], agg["device_n_events"])
    for col in ["device_usb_hours_with_connect", "device_usb_connect_burst_max"]:
        agg[col] = agg[col].fillna(0)
    logger.info("device features: %s", agg.shape)
    return agg

def build_email_features(interim_dir: Path) -> pd.DataFrame:
    email_path = interim_dir / "email.parquet"
    if not email_path.exists():
        logger.warning("email.parquet не найден, пропуск email-признаков")
        return pd.DataFrame(columns=["user", "day"])
    logger.info("Построение признаков из email.parquet")
    df = pd.read_parquet(email_path)
    df = df.dropna(subset=["date", "user"]).copy()
    df["day"] = df["date"].dt.date
    df["hour"] = df["date"].dt.hour
    df["weekday"] = df["date"].dt.weekday
    df["is_after_hours"] = ~df["hour"].between(WORK_START_HOUR, WORK_END_HOUR - 1)
    df["is_weekend"] = df["weekday"] >= 5
    df["to_n"] = df["to"].map(count_recipients) if "to" in df.columns else 0
    df["cc_n"] = df["cc"].map(count_recipients) if "cc" in df.columns else 0
    df["bcc_n"] = df["bcc"].map(count_recipients) if "bcc" in df.columns else 0
    df["total_recipients"] = df["to_n"] + df["cc_n"] + df["bcc_n"]
    df["has_external_recipient"] = df["to"].map(contains_external_address) if "to" in df.columns else False
    df["content_term_score"] = df["content"].map(lambda x: count_terms(x, EMAIL_SUSPICIOUS_TERMS)) if "content" in df.columns else 0
    df["has_attachment"] = (df["attachments"].fillna(0) > 0).astype(int) if "attachments" in df.columns else 0
    df["is_mass_mail"] = (df["total_recipients"] >= 10).astype(int)
    df["is_external_mass_mail"] = (df["has_external_recipient"] & df["is_mass_mail"].astype(bool)).astype(int)
    agg = df.groupby(["user", "day"]).agg(
        email_n_events=("id", "count"),
        email_n_external=("has_external_recipient", "sum"),
        email_avg_size=("size", "mean") if "size" in df.columns else ("id", "count"),
        email_n_attachments=("attachments", "sum") if "attachments" in df.columns else ("id", "count"),
        email_n_after_hours=("is_after_hours", "sum"),
        email_n_weekend=("is_weekend", "sum"),
        email_to_recipients_sum=("to_n", "sum"),
        email_cc_recipients_sum=("cc_n", "sum"),
        email_bcc_recipients_sum=("bcc_n", "sum"),
        email_total_recipients_sum=("total_recipients", "sum"),
        email_content_term_score=("content_term_score", "sum"),
        email_has_attachment_n=("has_attachment", "sum"),
        email_n_mass_mail=("is_mass_mail", "sum"),
        email_n_external_mass_mail=("is_external_mass_mail", "sum"),
    ).reset_index()
    agg["email_after_hours_ratio"] = safe_div(agg["email_n_after_hours"], agg["email_n_events"])
    agg["email_external_ratio"] = safe_div(agg["email_n_external"], agg["email_n_events"])
    agg["email_attachment_ratio"] = safe_div(agg["email_has_attachment_n"], agg["email_n_events"])
    agg["email_mass_mail_ratio"] = safe_div(agg["email_n_mass_mail"], agg["email_n_events"])
    agg["email_external_mass_mail_ratio"] = safe_div(agg["email_n_external_mass_mail"], agg["email_n_events"])
    agg["email_avg_recipients_per_mail"] = safe_div(agg["email_total_recipients_sum"], agg["email_n_events"])
    logger.info("email features: %s", agg.shape)
    return agg

def build_file_features(interim_dir: Path) -> pd.DataFrame:
    file_path = interim_dir / "file.parquet"
    if not file_path.exists():
        logger.warning("file.parquet не найден, пропуск file-признаков")
        return pd.DataFrame(columns=["user", "day"])
    logger.info("Построение признаков из file.parquet")
    df = pd.read_parquet(file_path)
    df = df.dropna(subset=["date", "user"]).copy()
    df["day"] = df["date"].dt.date
    df["hour"] = df["date"].dt.hour
    df["weekday"] = df["date"].dt.weekday
    df["is_after_hours"] = ~df["hour"].between(WORK_START_HOUR, WORK_END_HOUR - 1)
    df["is_weekend"] = df["weekday"] >= 5
    df["filename"] = df["filename"].astype(str) if "filename" in df.columns else ""
    df["is_suspicious_ext"] = df["filename"].map(lambda x: has_ext(x, SUSPICIOUS_FILE_EXTS))
    df["is_doc_ext"] = df["filename"].map(lambda x: has_ext(x, DOC_FILE_EXTS))
    agg = df.groupby(["user", "day"]).agg(
        file_n_events=("id", "count"),
        file_n_unique_pc=("pc", "nunique"),
        file_n_unique_names=("filename", "nunique"),
        file_n_suspicious_ext=("is_suspicious_ext", "sum"),
        file_n_doc_ext=("is_doc_ext", "sum"),
        file_n_after_hours=("is_after_hours", "sum"),
        file_n_weekend=("is_weekend", "sum"),
    ).reset_index()
    agg["file_after_hours_ratio"] = safe_div(agg["file_n_after_hours"], agg["file_n_events"])
    agg["file_doc_ratio"] = safe_div(agg["file_n_doc_ext"], agg["file_n_events"])
    agg["file_suspicious_ext_ratio"] = safe_div(agg["file_n_suspicious_ext"], agg["file_n_events"])
    agg["file_unique_name_ratio"] = safe_div(agg["file_n_unique_names"], agg["file_n_events"])
    agg["file_unique_pc_ratio"] = safe_div(agg["file_n_unique_pc"], agg["file_n_events"])
    logger.info("file features: %s", agg.shape)
    return agg

def build_usb_file_interaction_features(interim_dir: Path) -> pd.DataFrame:
    device_path = interim_dir / "device.parquet"
    file_path = interim_dir / "file.parquet"
    if not device_path.exists() or not file_path.exists():
        logger.warning("device.parquet или file.parquet не найден, пропуск usb-file interaction features")
        return pd.DataFrame(columns=["user", "day"])
    logger.info("Построение joint USB-file признаков")
    device_df = pd.read_parquet(device_path, columns=["date", "user", "activity"])
    file_df = pd.read_parquet(file_path, columns=["date", "user", "filename"])
    device_df = device_df.dropna(subset=["date", "user"]).copy()
    file_df = file_df.dropna(subset=["date", "user"]).copy()
    device_df["activity_l"] = device_df["activity"].astype(str).str.lower()
    device_df = device_df[device_df["activity_l"].str.contains("connect", na=False)].copy()
    if device_df.empty or file_df.empty:
        return pd.DataFrame(columns=["user", "day"])
    device_df["day"] = device_df["date"].dt.date
    device_df["hour"] = device_df["date"].dt.hour
    file_df["day"] = file_df["date"].dt.date
    file_df["hour"] = file_df["date"].dt.hour
    file_df["filename"] = file_df["filename"].astype(str)
    file_df["is_doc_ext"] = file_df["filename"].map(lambda x: has_ext(x, DOC_FILE_EXTS))
    usb_hourly = device_df.groupby(["user", "day", "hour"]).size().reset_index(name="usb_connects_in_hour")
    file_hourly = file_df.groupby(["user", "day", "hour"]).agg(file_events_in_hour=("filename", "count"), file_doc_events_in_hour=("is_doc_ext", "sum")).reset_index()
    joint = usb_hourly.merge(file_hourly, on=["user", "day", "hour"], how="left")
    joint["file_events_in_hour"] = joint["file_events_in_hour"].fillna(0)
    joint["file_doc_events_in_hour"] = joint["file_doc_events_in_hour"].fillna(0)
    result = joint.groupby(["user", "day"]).agg(
        usb_file_same_hour_events=("file_events_in_hour", "sum"),
        usb_file_same_hour_doc_events=("file_doc_events_in_hour", "sum"),
        usb_hours_with_file_activity=("file_events_in_hour", lambda s: (s > 0).sum()),
    ).reset_index()
    logger.info("usb-file interaction features: %s", result.shape)
    return result

def load_http_features(interim_dir: Path) -> pd.DataFrame:
    http_path = interim_dir / "http_daily_features.parquet"
    if not http_path.exists():
        logger.warning("http_daily_features.parquet не найден, пропуск http-признаков")
        return pd.DataFrame(columns=["user", "day"])
    logger.info("Загрузка признаков из http_daily_features.parquet")
    df = pd.read_parquet(http_path)
    df = df.rename(columns={c: f"http_{c}" for c in df.columns if c not in ("user", "day")})
    logger.info("http features: %s", df.shape)
    return df

def load_session_features(interim_dir: Path) -> pd.DataFrame:
    session_path = interim_dir / "session_daily_features.parquet"
    if not session_path.exists():
        logger.warning("session_daily_features.parquet не найден, пропуск session-признаков")
        return pd.DataFrame(columns=["user", "day"])
    logger.info("Загрузка признаков из session_daily_features.parquet")
    df = pd.read_parquet(session_path)
    logger.info("session features: %s", df.shape)
    return df

def load_psychometric(raw_dir: Path) -> pd.DataFrame:
    psy_path = raw_dir / "psychometric.csv"
    if not psy_path.exists():
        logger.warning("psychometric.csv не найден, пропуск признаков")
        return pd.DataFrame(columns=["user"])
    logger.info("Загрузка psychometric.csv ")
    df = pd.read_csv(psy_path)
    df = df.rename(columns={"user_id": "user"})
    cols = ["user", "O", "C", "E", "A", "N"]
    df = df[[c for c in cols if c in df.columns]]
    logger.info("psychometric: %s", df.shape)
    return df

def add_user_baseline_features(df: pd.DataFrame, cols: list[str], windows: tuple[int, ...] = (3, 7, 30)) -> pd.DataFrame:
    df = df.sort_values(["user", "day"]).copy()
    new_cols: dict[str, pd.Series] = {}
    for col in cols:
        if col not in df.columns:
            continue
        base_series = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        grouped_base = df.assign(_base=base_series).groupby("user")["_base"]
        for w in windows:
            min_periods = 2 if w <= 3 else 3
            rolling_mean = grouped_base.transform(lambda s: s.shift(1).rolling(w, min_periods=min_periods).mean())
            rolling_std = grouped_base.transform(lambda s: s.shift(1).rolling(w, min_periods=min_periods).std())
            rolling_max = grouped_base.transform(lambda s: s.shift(1).rolling(w, min_periods=min_periods).max())
            rolling_min = grouped_base.transform(lambda s: s.shift(1).rolling(w, min_periods=min_periods).min())
            delta = base_series - rolling_mean
            z = delta / rolling_std.replace(0, np.nan)
            ratio_to_mean = safe_div(base_series, rolling_mean)
            is_spike = (base_series > rolling_max.fillna(0)).astype(int)
            new_cols[f"{col}_mean_{w}d"] = rolling_mean.fillna(0.0).astype(float)
            new_cols[f"{col}_std_{w}d"] = rolling_std.fillna(0.0).astype(float)
            new_cols[f"{col}_max_{w}d"] = rolling_max.fillna(0.0).astype(float)
            new_cols[f"{col}_min_{w}d"] = rolling_min.fillna(0.0).astype(float)
            new_cols[f"{col}_delta_{w}d"] = delta.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(float)
            new_cols[f"{col}_z_{w}d"] = z.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(float)
            new_cols[f"{col}_ratio_to_mean_{w}d"] = ratio_to_mean.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(float)
            new_cols[f"{col}_is_spike_{w}d"] = is_spike.fillna(0).astype(int)
    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        df = df.copy()
    return df

def add_ema_features(df: pd.DataFrame, cols: list[str], spans: tuple[int, ...] = (3, 7)) -> pd.DataFrame:
    df = df.sort_values(["user", "day"]).copy()
    new_cols: dict[str, pd.Series] = {}
    for col in cols:
        if col not in df.columns:
            continue
        base_series = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        grouped_base = df.assign(_base=base_series).groupby("user")["_base"]
        for span in spans:
            ema = grouped_base.transform(lambda s: s.shift(1).ewm(span=span, adjust=False, min_periods=2).mean())
            new_cols[f"{col}_ema_{span}d"] = ema.fillna(0.0).astype(float)
            new_cols[f"{col}_delta_to_ema_{span}d"] = (base_series - ema).replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(float)
    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        df = df.copy()
    return df

def add_lag_features(df: pd.DataFrame, cols: list[str], lags: tuple[int, ...] = (1, 3, 7)) -> pd.DataFrame:
    df = df.sort_values(["user", "day"]).copy()
    new_cols: dict[str, pd.Series] = {}
    for col in cols:
        if col not in df.columns:
            continue
        base_series = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        grouped_base = df.assign(_base=base_series).groupby("user")["_base"]
        for lag in lags:
            lagged = grouped_base.transform(lambda s: s.shift(lag))
            new_cols[f"{col}_lag_{lag}d"] = lagged.fillna(0.0).astype(float)
            new_cols[f"{col}_delta_lag_{lag}d"] = (base_series - lagged).replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(float)
    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        df = df.copy()
    return df

def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["usb_to_file_ratio"] = safe_div(df.get("device_n_connect", 0), df.get("file_n_events", 0))
    df["doc_to_all_file_ratio"] = safe_div(df.get("file_n_doc_ext", 0), df.get("file_n_events", 0))
    df["external_email_to_all_email_ratio"] = safe_div(df.get("email_n_external", 0), df.get("email_n_events", 0))
    df["after_hours_total_activity"] = (df.get("logon_n_after_hours", 0) + df.get("device_n_after_hours", 0) + df.get("email_n_after_hours", 0) + df.get("file_n_after_hours", 0))
    df["total_activity"] = (df.get("logon_n_events", 0) + df.get("device_n_events", 0) + df.get("email_n_events", 0) + df.get("file_n_events", 0) + df.get("http_n_requests", 0))
    df["after_hours_total_ratio"] = safe_div(df["after_hours_total_activity"], df["total_activity"])
    df["usb_doc_overlap_ratio"] = safe_div(df.get("usb_file_same_hour_doc_events", 0), df.get("file_n_doc_ext", 0))
    df["http_sensitive_ratio_total"] = safe_div(df.get("http_n_wikileaks", 0) + df.get("http_n_jobsearch", 0) + df.get("http_n_keylogger", 0), df.get("http_n_requests", 0))
    return df

def add_cross_source_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["risk_after_hours_usb"] = ((df.get("logon_n_after_hours", 0) > 0) & (df.get("device_n_connect", 0) > 0)).astype(int)
    df["risk_usb_http_sensitive"] = ((df.get("device_n_connect", 0) > 0) & ((df.get("http_n_wikileaks", 0) > 0) | (df.get("http_n_filesharing", 0) > 0))).astype(int)
    df["risk_admin_like_keylogger_email"] = ((df.get("http_n_keylogger", 0) > 0) & (df.get("email_content_term_score", 0) > 0)).astype(int)
    df["risk_usb_after_hours_files"] = ((df.get("device_n_connect_after_hours", 0) > 0) & (df.get("file_n_after_hours", 0) > 0)).astype(int)
    df["risk_jobsearch_usb_doc"] = ((df.get("http_n_jobsearch", 0) > 0) & (df.get("device_n_connect", 0) > 0) & (df.get("file_n_doc_ext", 0) > 0)).astype(int)
    df["risk_usb_file_window"] = (df.get("usb_file_same_hour_events", 0) > 0).astype(int)
    df["risk_session_usb_doc"] = (df.get("sess_n_usb_doc", 0) > 0).astype(int)
    df["risk_session_after_hours_usb_file"] = ((df.get("sess_n_after_hours", 0) > 0) & (df.get("sess_n_usb_and_file", 0) > 0)).astype(int)
    df["risk_external_mail_with_usb"] = ((df.get("email_n_external", 0) > 0) & (df.get("device_n_connect", 0) > 0)).astype(int)
    df["risk_external_mail_with_docs"] = ((df.get("email_n_external", 0) > 0) & (df.get("file_n_doc_ext", 0) > 0)).astype(int)
    df["risk_weekend_usb_doc"] = ((df.get("device_n_connect_weekend", 0) > 0) & (df.get("file_n_doc_ext", 0) > 0)).astype(int)
    df["risk_http_jobsearch_after_hours"] = ((df.get("http_n_jobsearch", 0) > 0) & (df.get("logon_n_after_hours", 0) > 0)).astype(int)
    df["risk_mass_external_email"] = (df.get("email_n_external_mass_mail", 0) > 0).astype(int)
    df["risk_usb_doc_high_user_deviation"] = ((df.get("sess_n_usb_doc_z_7d", 0) > 2.0) | (df.get("file_n_doc_ext_z_7d", 0) > 2.0) | (df.get("device_n_connect_z_7d", 0) > 2.0)).astype(int)
    df["risk_after_hours_behavioral_drift"] = ((df.get("logon_n_after_hours_delta_7d", 0) > 0) & (df.get("device_n_connect_after_hours_delta_7d", 0) > 0)).astype(int)
    return df

def main() -> None:
    config = load_config()
    interim_dir = PROJECT_ROOT / config["paths"]["interim_dir"]
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"] / "r4.2"
    logon_feat = build_logon_features(interim_dir)
    device_feat = build_device_features(interim_dir)
    email_feat = build_email_features(interim_dir)
    file_feat = build_file_features(interim_dir)
    usb_file_feat = build_usb_file_interaction_features(interim_dir)
    session_feat = load_session_features(interim_dir)
    http_feat = load_http_features(interim_dir)
    psycho_feat = load_psychometric(raw_dir)
    logger.info("Merge признаков по (user, day) ")
    merged = logon_feat
    for feat_df in [device_feat, email_feat, file_feat, usb_file_feat, session_feat, http_feat]:
        if not feat_df.empty:
            merged = merged.merge(feat_df, on=["user", "day"], how="left")
    if not psycho_feat.empty:
        merged = merged.merge(psycho_feat, on="user", how="left")
    merged = add_ratio_features(merged)
    baseline_cols = ["logon_n_events","logon_n_after_hours","logon_after_hours_ratio","device_n_connect","device_n_connect_after_hours","device_usb_hours_with_connect","device_usb_connect_burst_max","device_connect_after_hours_ratio","email_n_events","email_n_external","email_content_term_score","email_total_recipients_sum","email_external_ratio","file_n_events","file_n_doc_ext","file_doc_ratio","file_suspicious_ext_ratio","usb_file_same_hour_events","usb_file_same_hour_doc_events","usb_hours_with_file_activity","http_n_requests","http_n_wikileaks","http_n_jobsearch","http_n_keylogger","http_suspicious_http_ratio","http_sensitive_ratio_total","sess_n_sessions","sess_total_duration_minutes","sess_max_duration_minutes","sess_total_usb_connects","sess_total_file_events","sess_total_file_doc_events","sess_n_usb_and_file","sess_n_usb_doc","sess_n_usb_suspicious","sess_usb_per_session","sess_file_per_session","sess_usb_doc_ratio","sess_usb_file_ratio","after_hours_total_activity","after_hours_total_ratio","usb_to_file_ratio","usb_doc_overlap_ratio"]
    merged = add_user_baseline_features(merged, baseline_cols, windows=(3, 7, 30))
    merged = add_ema_features(merged, cols=["device_n_connect","device_n_connect_after_hours","email_n_external","file_n_doc_ext","http_n_wikileaks","sess_n_usb_doc","after_hours_total_activity"], spans=(3, 7))
    merged = add_lag_features(merged, cols=["device_n_connect","email_n_external","file_n_doc_ext","http_n_wikileaks","sess_n_usb_doc","after_hours_total_activity"], lags=(1, 3, 7))
    merged = add_cross_source_features(merged)
    numeric_cols = merged.select_dtypes(include="number").columns
    merged[numeric_cols] = merged[numeric_cols].fillna(0)
    merged[numeric_cols] = merged[numeric_cols].apply(pd.to_numeric, errors="coerce")
    merged[numeric_cols] = merged[numeric_cols].replace([float("inf"), float("-inf")], 0.0)
    merged[numeric_cols] = merged[numeric_cols].fillna(0.0)
    n_inf = np.isinf(merged[numeric_cols].to_numpy(dtype=float)).sum()
    logger.info("inf в числовых колонках после очистки: %d", int(n_inf))
    labels_path = interim_dir / "insider_labels.csv"
    if labels_path.exists():
        labels = pd.read_csv(labels_path)
        labels["day"] = pd.to_datetime(labels["day"]).dt.date
        merged["day"] = pd.to_datetime(merged["day"]).dt.date
        merged = merged.merge(labels[["user", "day", "is_malicious", "scenarios", "scenario_labels"]], on=["user", "day"], how="left")
        merged["is_malicious"] = merged["is_malicious"].fillna(0).astype(int)
        logger.info("Merged разметка insider_labels.csv: malicious_days=%s", merged["is_malicious"].sum())
    else:
        logger.warning("insider_labels.csv не найден. Запуск src.features.parse_labels")
        merged["is_malicious"] = 0
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "user_day_features.parquet"
    merged.to_parquet(out_path, index=False)
    logger.info("Таблица признаков: %s", merged.shape)
    logger.info("Колонки: %s", list(merged.columns))
    logger.info("Сохранено в %s", out_path)

if __name__ == "__main__":
    main()