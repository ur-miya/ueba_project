from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def esc(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "<p>Нет записей для отображения.</p>"
    head = "".join([f"<th>{esc(c)}</th>" for c in cols])
    rows = []
    for _, r in df[cols].iterrows():
        tds = "".join([f"<td>{esc(r[c])}</td>" for c in cols])
        rows.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HTML anomaly report")
    parser.add_argument("--input-csv", type=str, default="reports/inference_results.csv")
    parser.add_argument("--explain-csv", type=str, default="reports/anomaly_explanations.csv")
    parser.add_argument("--output-html", type=str, default="reports/anomaly_report.html")
    args = parser.parse_args()

    _ = load_config()
    infer_df = pd.read_csv(PROJECT_ROOT / args.input_csv, low_memory=False)
    explain_df = pd.read_csv(PROJECT_ROOT / args.explain_csv, low_memory=False) if (PROJECT_ROOT / args.explain_csv).exists() else pd.DataFrame()

    total_rows = len(infer_df)
    anomaly_rows = int(infer_df["predicted_anomaly"].sum()) if "predicted_anomaly" in infer_df.columns else 0
    anomaly_rate = (anomaly_rows / total_rows * 100.0) if total_rows else 0.0

    top_anom = infer_df.sort_values("reconstruction_error", ascending=False).head(20).copy()
    if not explain_df.empty:
        merge_cols = [c for c in ["user", "day", "reconstruction_error", "security_explanation", "analyst_comment", "top_error_features", "top_baseline_deviation_features"] if c in explain_df.columns]
        if "user" in merge_cols and "day" in merge_cols:
            top_anom = top_anom.merge(explain_df[merge_cols], on=[c for c in ["user", "day"] if c in merge_cols], how="left", suffixes=("", "_exp"))

    scenario_block = ""
    if "scenario_labels" in infer_df.columns:
        scen = infer_df[infer_df["predicted_anomaly"] == 1]["scenario_labels"].fillna("Unlabeled").value_counts().reset_index()
        scen.columns = ["scenario_labels", "count"]
        scenario_block = make_table(scen, ["scenario_labels", "count"])

    top_cols = [c for c in ["user", "day", "reconstruction_error", "predicted_anomaly", "security_explanation", "analyst_comment", "top_error_features", "top_baseline_deviation_features", "scenario_labels"] if c in top_anom.columns]

    html = f"""
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anomaly Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; color: #222; background: #fafafa; }}
h1, h2 {{ margin-bottom: 12px; }}
.grid {{ display: grid; grid-template-columns: repeat(3, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
.card {{ background: #fff; border: 1px solid #ddd; border-radius: 10px; padding: 16px; }}
table {{ width: 100%; border-collapse: collapse; background: #fff; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; font-size: 14px; }}
th {{ background: #f0f0f0; }}
small {{ color: #666; }}
</style>
</head>
<body>
<h1>Отчёт по аномалиям</h1>
<p>Отчёт сформирован по результатам инференса на симуляции потокового мониторинга stream_sim.</p>
<div class="grid">
  <div class="card"><h2>Всего записей</h2><p>{total_rows}</p></div>
  <div class="card"><h2>Аномалий</h2><p>{anomaly_rows}</p></div>
  <div class="card"><h2>Доля аномалий</h2><p>{anomaly_rate:.2f}%</p></div>
</div>
<h2>Распределение сработок</h2>
{scenario_block}
<h2>Топ аномалий</h2>
{make_table(top_anom, top_cols)}
</body>
</html>
"""

    out_path = PROJECT_ROOT / args.output_html
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()