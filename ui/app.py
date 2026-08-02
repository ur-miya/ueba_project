from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
STREAM_DIR = PROJECT_ROOT / "data" / "stream_sim"

st.set_page_config(page_title="UEBA Anomaly Detection UI", layout="wide")


def run_cmd_live(cmd: list[str], stage_name: str = "Выполнение") -> tuple[int, str]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT) + os.pathsep + existing_pythonpath
        if existing_pythonpath
        else str(PROJECT_ROOT)
    )

    log_placeholder = st.empty()
    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    output_lines: list[str] = []
    progress_value = 0

    progress_bar = progress_placeholder.progress(0, text=f"{stage_name}: запуск...")
    status_box = status_placeholder.status(stage_name, expanded=True)

    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    try:
        for raw_line in iter(proc.stdout.readline, ""):
            line = raw_line.rstrip()
            if not line:
                continue

            output_lines.append(line)
            log_placeholder.code("\n".join(output_lines[-40:]), language="bash")
            low = line.lower()

            if "loading inference dataset" in low:
                progress_value = max(progress_value, 5)
            elif "scoring window day=" in low or "scoring day=" in low:
                progress_value = min(95, progress_value + 1)
            elif "inference done:" in low or "сохранён inference_results" in low:
                progress_value = 100
            elif "обучение автоэнкодера" in low or "обучение модели" in low:
                progress_value = max(progress_value, 5)
            elif "эпоха" in low or "epoch" in low:
                m = re.search(r"(?:эпоха|epoch)\s+(\d+)/(\d+)", low)
                if m:
                    cur_epoch = int(m.group(1))
                    total_epoch = int(m.group(2))
                    epoch_progress = int(5 + 90 * cur_epoch / total_epoch)
                    progress_value = max(progress_value, epoch_progress)
            elif "модель сохранена" in low or "saved model" in low:
                progress_value = max(progress_value, 95)
            elif "оценка на test" in low or "сохранены порог и метаданные" in low:
                progress_value = 100
            elif "explanations saved" in low:
                progress_value = 100
            elif "html" in low and "report" in low:
                progress_value = max(progress_value, 95)

            progress_bar.progress(min(progress_value, 100), text=f"{stage_name}: {line[:120]}")
            status_box.write(line)

        proc.wait()
    finally:
        if proc.stdout:
            proc.stdout.close()

    rc = proc.returncode
    full_output = "\n".join(output_lines)

    if rc == 0:
        progress_bar.progress(100, text=f"{stage_name}: завершено")
        status_box.update(label=f"{stage_name} - успешно", state="complete", expanded=False)
    else:
        status_box.update(label=f"{stage_name} - ошибка", state="error", expanded=True)

    return rc, full_output


def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def read_json_safe(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def status_badge(ok: bool, text: str) -> None:
    if ok:
        st.success(text)
    else:
        st.warning(text)


def find_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def format_metric_value(df: pd.DataFrame, candidates: list[str], as_int: bool = False) -> str:
    for col in candidates:
        if col in df.columns and not df.empty:
            value = df[col].iloc[0] if len(df[col]) == 1 else df[col].sum()
            if pd.isna(value):
                continue
            return str(int(value)) if as_int else f"{float(value):.4f}"
    return "—"


def best_sort_column(df: pd.DataFrame) -> str | None:
    priority = [
        "final_score",
        "ensemble_score",
        "usb_risk_score",
        "usb_score",
        "reconstruction_error",
    ]
    for col in priority:
        if col in df.columns:
            return col
    return None


st.title("UEBA: Insider Threat Detection")
st.caption("Интерфейс для основных функций: обучение модели, инференс на stream_sim и построение отчёта.")

with st.sidebar:
    st.header("Артефакты")

    model_candidates = [
        MODELS_DIR / "autoencoder_model.pt",
        MODELS_DIR / "model_autoencoder.pt",
        MODELS_DIR / "usb_model.joblib",
        MODELS_DIR / "usb_classifier.joblib",
        MODELS_DIR / "inference_bundle.joblib",
    ]
    threshold_candidates = [
        MODELS_DIR / "threshold.json",
        MODELS_DIR / "autoencoder_threshold.json",
    ]

    model_exists = any(path.exists() for path in model_candidates)
    threshold_exists = any(path.exists() for path in threshold_candidates)
    stream_exists = (STREAM_DIR / "stream_sim.parquet").exists()

    status_badge(model_exists, "Модель autoencoder_model.pt найдена" if model_exists else "Модель не найдена")
    status_badge(threshold_exists, "Файл порога/метаданных autoencoder_threshold.json найден" if threshold_exists else "Файл порога/метаданных не найден")
    status_badge(stream_exists, "stream_sim.parquet найден" if stream_exists else "stream_sim.parquet не найден")

    meta_path = find_first_existing(threshold_candidates)
    meta = read_json_safe(meta_path) if meta_path else {}
    if meta:
        st.markdown("### Параметры модели")
        keys = [
            "threshold",
            "latent_dim",
            "hidden_dim",
            "dropout",
            "calib_f1",
            "calib_precision",
            "calib_recall",
        ]
        filtered = {k: meta.get(k) for k in keys if k in meta}
        if filtered:
            st.json(filtered)


tab1, tab2, tab3 = st.tabs(["Обучение", "Инференс", "Отчёты"])

with tab1:
    st.subheader("Обучение модели")
    st.write("Запуск подготовки разбиения данных и обучения автоэнкодера.")

    col1, col2, col3 = st.columns(3)
    train_frac = col1.number_input("train-frac", min_value=0.1, max_value=0.9, value=0.60, step=0.05)
    val_frac = col2.number_input("val-frac", min_value=0.05, max_value=0.5, value=0.15, step=0.05)
    calib_frac = col3.number_input("calib-frac", min_value=0.05, max_value=0.3, value=0.10, step=0.05)

    col4, col5, col6 = st.columns(3)
    stream_frac = col4.number_input("stream-frac", min_value=0.05, max_value=0.5, value=0.20, step=0.05)
    epochs = col5.number_input("epochs", min_value=5, max_value=500, value=50, step=5)
    latent_dim = col6.number_input("latent-dim", min_value=2, max_value=128, value=16, step=2)

    col7, col8, col9 = st.columns(3)
    hidden_dim = col7.number_input("hidden-dim", min_value=8, max_value=512, value=64, step=8)
    dropout = col8.number_input("dropout", min_value=0.0, max_value=0.8, value=0.10, step=0.05)
    weight_decay = col9.number_input("weight-decay", min_value=0.0, max_value=0.01, value=0.00001, step=0.00001, format="%.5f")

    if st.button("Запустить split + train", type="primary"):
        cmd1 = [
            sys.executable,
            "-m",
            "src.features.split_and_normalize",
            "--train-frac", str(train_frac),
            "--val-frac", str(val_frac),
            "--calib-frac", str(calib_frac),
            "--stream-frac", str(stream_frac),
        ]
        rc1, out1 = run_cmd_live(cmd1, stage_name="Split and normalize")
        st.code(out1, language="bash")
        if rc1 != 0:
            st.error("split_and_normalize завершился с ошибкой")
        else:
            cmd2 = [
                sys.executable,
                "-m",
                "src.models.train_autoencoder",
                "--epochs", str(int(epochs)),
                "--latent-dim", str(int(latent_dim)),
                "--hidden-dim", str(int(hidden_dim)),
                "--dropout", str(float(dropout)),
                "--weight-decay", str(float(weight_decay)),
            ]
            rc2, out2 = run_cmd_live(cmd2, stage_name="Train autoencoder")
            st.code(out2, language="bash")
            if rc2 == 0:
                st.success("Обучение завершено успешно")
            else:
                st.error("train_autoencoder завершился с ошибкой")

with tab2:
    st.subheader("Инференс на stream_sim")
    st.write("Режим непрерывного анализа: scoring по окнам из stream_sim.parquet (или пользовательского parquet).")

    batch_mode = st.selectbox("Режим scoring", ["day", "full"], index=0)
    custom_input = st.text_input("Путь к parquet (опционально)", value="")

    if st.button("Запустить inference", type="primary"):
        cmd = [sys.executable, "-m", "src.inference.run_inference", "--batch-mode", batch_mode]
        if custom_input.strip():
            cmd.extend(["--input-path", custom_input.strip()])
        rc, out = run_cmd_live(cmd, stage_name="Run inference")
        st.code(out, language="bash")
        if rc == 0:
            st.success("Инференс завершён")
        else:
            st.error("run_inference завершился с ошибкой")

    infer_df = read_csv_safe(REPORTS_DIR / "inference_results.csv")
    if not infer_df.empty:
        st.markdown("### Результаты инференса")
        c1, c2, c3 = st.columns(3)
        total_rows = len(infer_df)

        pred_col = None
        for col in ["final_pred", "ensemble_pred", "usb_pred", "predicted_anomaly"]:
            if col in infer_df.columns:
                pred_col = col
                break

        anomaly_rows = int(infer_df[pred_col].sum()) if pred_col else 0
        anomaly_rate = (anomaly_rows / total_rows * 100.0) if total_rows else 0.0

        c1.metric("Всего строк", total_rows)
        c2.metric("Аномалий", anomaly_rows)
        c3.metric("Доля аномалий, %", f"{anomaly_rate:.2f}")
        

        preferred_cols = [
            "user",
            "day",
            "final_score",
            "ensemble_score",
            "usb_risk_score",
            "usb_score",
            "reconstruction_error",
            "final_pred",
            "ensemble_pred",
            "usb_pred",
            "predicted_anomaly",
            "decision_source",
            "security_explanation",
            "top_error_features",
            "scenario_labels",
        ]
        display_cols = [c for c in preferred_cols if c in infer_df.columns]

        sort_col = best_sort_column(infer_df)
        if sort_col:
            st.dataframe(infer_df.sort_values(sort_col, ascending=False)[display_cols].head(50), use_container_width=True)
        else:
            st.dataframe(infer_df[display_cols].head(50), use_container_width=True)

with tab3:
    st.subheader("Формирование объяснений и отчёта")
    st.write("Построение anomaly_explanations.csv и HTML-отчёта по найденным аномалиям.")

    top_k = st.slider("Сколько top baseline features показывать", min_value=3, max_value=10, value=5)

    c1, c2 = st.columns(2)
    if c1.button("Построить explanations"):
        cmd = [sys.executable, "-m", "src.reporting.explain_anomalies", "--top-k", str(int(top_k))]
        rc, out = run_cmd_live(cmd, stage_name="Explain anomalies")
        st.code(out, language="bash")
        if rc == 0:
            st.success("anomaly_explanations.csv сформирован")
        else:
            st.error("explain_anomalies завершился с ошибкой")

    if c2.button("Построить HTML report"):
        module_name = "src.reporting.build_html_report"
        if not (PROJECT_ROOT / "src" / "reporting" / "build_html_report.py").exists() and (PROJECT_ROOT / "src" / "reporting" / "build_report.py").exists():
            module_name = "src.reporting.build_report"
        cmd = [sys.executable, "-m", module_name]
        rc, out = run_cmd_live(cmd, stage_name="Build HTML report")
        st.code(out, language="bash")
        if rc == 0:
            st.success("HTML-отчёт сформирован")
        else:
            st.error("build_report завершился с ошибкой")

    explain_df = read_csv_safe(REPORTS_DIR / "anomaly_explanations.csv")
    if not explain_df.empty:
        st.markdown("### Объяснённые аномалии")
        cols = [
            c for c in [
                "user",
                "day",
                "final_score",
                "usb_score",
                "reconstruction_error",
                "security_explanation",
                "analyst_comment",
                "top_baseline_deviation_features",
            ] if c in explain_df.columns
        ]
        st.dataframe(explain_df[cols].head(50), use_container_width=True)

    report_path_html = REPORTS_DIR / "anomaly_report.html"
    if report_path_html.exists():
        st.markdown("### HTML-отчёт")
        st.markdown(f"Файл найден: `{report_path_html}`")
        with open(report_path_html, "rb") as f:
            st.download_button(
                "Скачать anomaly_report.html",
                data=f.read(),
                file_name="anomaly_report.html",
                mime="text/html",
            )