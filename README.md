# UEBA PoC — обнаружение аномального поведения пользователей на CERT r4.2

End-to-end пайплайн UEBA для synthetic insider-threat датасета CERT r4.2: загрузка и разбор логов, построение user-day признаков, обучение модели на нормальном поведении, инференс в псевдопотоке и формирование объяснимых ИБ-отчётов.

Основная идея пайплайна: обучить модель на нормальном поведении пользователей, затем выявлять дни, в которых профиль активности заметно отклоняется от собственной исторической нормы пользователя и/или от типичных паттернов выборки.

## Датасет

Используется **CERT Insider Threat Test Dataset, release r4.2** - синтетический датасет Carnegie Mellon University / SEI для задач обнаружения инсайдеров. В нём содержатся события logon, device, http, email, file и psychometric по примерно 1000 пользователям на горизонте около 500 дней, а также отдельная разметка сценариев insider activity.

Источник: [KiltHub / CMU SEI](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247)

Целевые сценарии в r4.2:
- `r4.2-1` — работа после часов, USB, посещение wikileaks, дальнейший уход из компании;
- `r4.2-2` — job search, рост USB-активности, копирование данных перед увольнением;
- `r4.2-3` — злоупотребление админскими привилегиями, использование чужой учётной записи.

## Реализованные функции

Пайплайн покрывает следующие этапы:
- загрузка и распаковка датасета с проверкой контрольных сумм;
- парсинг сырых логов и приведение их к parquet-формату;
- построение единой daily-таблицы признаков `(user, day)`;
- построение baseline / rolling / lag / EMA / cross-source признаков;
- временное разбиение на `train`, `val`, `calib`, `test`, `stream_sim` без утечки из будущего;
- обучение автоэнкодера на нормальных днях;
- подбор порога по отдельному calibration-набору;
- инференс на отложенном тесте и на псевдопотоке `stream_sim`;
- объяснение аномалий и генерация HTML-отчёта;
- Streamlit UI как оболочка над CLI-скриптами.

## Структура проекта

```text
configs/                 конфигурация проекта
  config.yaml

data/
  raw/                   скачанные и распакованные данные CERT r4.2
  interim/               parquet после парсинга логов и промежуточные агрегаты
  processed/             train/val/calib/test/stream_sim и итоговые признаки
  stream_sim/            данные для эмуляции непрерывного мониторинга

logs/                    логи выполнения скриптов
models/                  обученные модели, scaler, threshold metadata
reports/                 inference results, explanations, html reports, figures
ui/                      Streamlit UI

src/
  data/                  загрузка датасета, чтение сырых логов, EDA
  features/              labels, feature engineering, split, normalize
  models/                обучение автоэнкодера и сохранение артефактов
  inference/             scoring на test/stream_sim
  reporting/             объяснения и HTML-отчёты
```

## Доступ к данным

Для удобства проверки подготовленные данные хранятся на Google Drive.

**Google Drive:** `https://drive.google.com/drive/folders/1qeOX1ApW4VHHIJtZChY9PBxfIxGqan43?usp=sharing`

При необходимости:
- скачать данные в папки `data/interim/`, `data/processed/` и `data/stream_sim/` по ссылке;
- восстановить `data/raw/` локально через скрипт `src.data.download_dataset`.


## Установка

Рекомендуемое окружение: Python 3.11.

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск пайплайна

Минимальная последовательность такая:

```bash
python -m src.data.download_dataset
python -m src.data.load_logs --file logon,device,file,email,psychometric
python -m src.features.build_http_features
python -m src.features.parse_labels
python -m src.features.build_session_features
python -m src.features.build_features
python -m src.features.split_and_normalize --train-frac 0.60 --val-frac 0.15 --calib-frac 0.10 --stream-frac 0.20
python -m src.models.usb_doc_detector   --contamination 0.01   --n-estimators 300   --min-percentile 95  --max-percentile 99.0   --min-usb-events 1   --min-doc-events 1   --min-zscore 1.0
python -m src.models.train_autoencoder --epochs 50 --latent-dim 16 --hidden-dim 64 --dropout 0.1 --weight-decay 1e-5
python -m src.inference.run_inference --batch-mode day
python -m src.reporting.explain_anomalies --top-k 5
python -m src.reporting.build_report
```

## Подробнее по этапам

### 1. Загрузка датасета

Скрипт `src.data.download_dataset` скачивает CERT r4.2 и связанные служебные файлы из KiltHub / Figshare, поддерживает докачку по HTTP Range, проверяет SHA-256 и при необходимости автоматически распаковывает `.tar.bz2` архивы в `data/raw/`.

Запуск:

```bash
python -m src.data.download_dataset
python -m src.data.download_dataset --only r4.2.tar.bz2
python -m src.data.download_dataset --skip-extract
```

После загрузки в `data/raw/` обычно появляются:
- `r4.2.tar.bz2` — основной архив датасета;
- `answers.tar.bz2` — ground-truth разметка сценариев;
- `SEI_Insider_README.txt` — описание структуры данных;
- `CHECKSUMS-sha256.txt` — контрольные суммы.

### 2. Быстрый EDA

Скрипт `src.data.eda` быстро проверяет временной диапазон данных, активность пользователей по типам событий и соотнести временные окна с инсайдерскими сценариями.

Запуск:

```bash
python -m src.data.eda
```

### 3. Парсинг разметки

Скрипт `src.features.parse_labels` разбирает `data/raw/answers/` и формирует единую daily-разметку `insider_labels.csv`. Парсер читает файлы построчно и извлекает только нужные поля, прежде всего дату и пользователя, после чего агрегирует разметку на уровень `(user, day)`.

Запуск:

```bash
python -m src.features.parse_labels
```

### 4. Построение признаков

Скрипт `src.features.build_features` формирует общую таблицу `data/processed/user_day_features.parquet` на уровне `(user, day)` из следующих источников:
- `logon`
- `device`
- `http` и его агрегаты
- `email`
- `file`
- `psychometric`
- производные session-based признаки, собранные ранее

В таблицу добавляются:
- простые daily-счётчики;
- after-hours и weekend признаки;
- USB / file / email / http риск-сигналы;
- baseline-признаки по пользователю;
- rolling mean / std / max / min;
- delta, z-score, ratio-to-mean, spike flags;
- EMA и lag признаки;
- cross-source признаки, объединяющие разные каналы поведения.

Запуск:

```bash
python -m src.features.build_features
```

Результат:

```text
data/processed/user_day_features.parquet
```

### 5. Split и нормализация

Скрипт `src.features.split_and_normalize` выполняет **временное** разбиение и нормализацию числовых признаков только по train-статистикам. 

Текущая логика разбиения:
- `train` — ранняя часть периода, только normal-дни;
- `val` — следующая часть периода, только normal-дни;
- `calib` — отдельный calibration-набор с normal + malicious для выбора порога;
- `test` — полностью отложенный набор для честной финальной оценки;
- `stream_sim` — последний хронологический отрезок для имитации "живого" scoring.

Скалер сохраняется в `models/scaler.joblib` и затем одинаково применяется к `val`, `calib`, `test` и `stream_sim`.

Запуск:

```bash
python -m src.features.split_and_normalize
python -m src.features.split_and_normalize --train-frac 0.60 --val-frac 0.15 --calib-frac 0.10 --stream-frac 0.20
```

Типовые выходы:

```text
data/processed/train.parquet
data/processed/val.parquet
data/processed/calib.parquet
data/processed/test.parquet
data/processed/stream_sim.parquet
models/scaler.joblib
```

### 6. USB / DOC detector

Перед обучением автоэнкодера в пайплайне используется отдельный детектор `usb_doc_detector`, supervised-модель для сигналов, связанных с USB-активностью и документами. Он усиливает обнаружение сценариев, где аномалия проявляется не только как общий рост reconstruction error, но и как более конкретный паттерн: подключение USB, работа с документами, совпадение USB и file activity, отклонение от пользовательского baseline по этим каналам.

Детектор обучается на уже собранной таблице признаков `user_day_features` или на её train/calib-частях и использует признаки:
- `device_n_connect`, `device_n_connect_after_hours`;
- `file_n_doc_ext`, `file_doc_ratio`;
- `usb_file_same_hour_events`, `usb_file_same_hour_doc_events`;
- `sess_n_usb_doc`, `sess_n_usb_and_file`;
- user-relative rolling / z-score / lag признаки по USB и DOC активности.

Результат представляет отдельные артефакты модели и дополнительные поля в инференсе, например `usb_score`, `usb_pred`, `final_score`, `decision_source`. Это позволяет использовать ensemble-политику, где автоэнкодер отвечает за общий behavioural drift, а `usb_doc_detector` - за более специфичные exfiltration-паттерны.

Запуск:

```bash
python -m src.models.usb_doc_detector
```

### 7. Обучение модели

Скрипт `src.models.train_autoencoder` обучает полносвязный PyTorch-автоэнкодер на **нормальном поведении** пользователей. На вход подаются только normal-дни из `train`, а аномальность затем определяется по reconstruction error на новых данных. Порог детекции подбирается по отдельному `calib`-набору. 

Скрипт:
- читает `train/val/calib/test`;
- обучает автоэнкодер;
- считает reconstruction error;
- выбирает threshold по calibration-набору;
- сохраняет модель и threshold metadata;
- оценивает итоговое качество на test.

Запуск:

```bash
python -m src.models.train_autoencoder
python -m src.models.train_autoencoder --epochs 50 --latent-dim 16 --hidden-dim 64 --dropout 0.1 --weight-decay 1e-5
python -m src.models.train_autoencoder --load-existing
```

Типовые артефакты:

```text
models/autoencoder_model.pt
models/autoencoder_threshold.json
reports/test_evaluation.csv
```

### 8. Инференс

Скрипт `src.inference.run_inference` выполняет scoring по `stream_sim` или по переданному parquet-файлу. В зависимости от версии он может использовать только автоэнкодер или расширенную схему с дополнительными USB/ensemble сигналами.

Базовый запуск:

```bash
python -m src.inference.run_inference --batch-mode day
python -m src.inference.run_inference --batch-mode full
python -m src.inference.run_inference --batch-mode day --input-path data/processed/stream_sim.parquet
```

Основной выходной файл:

```text
reports/inference_results.csv
```

### 9. Объяснение аномалий

Скрипт `src.reporting.explain_anomalies` берёт результаты инференса и строит более интерпретируемое объяснение. Туда попадают top baseline deviations и краткий security-oriented комментарий.

Запуск:

```bash
python -m src.reporting.explain_anomalies --top-k 5
```

Выход:

```text
reports/anomaly_explanations.csv
```

### 10. HTML-отчёт

Финальный отчёт строится скриптом `src.reporting.build_report`.

Запуск:

```bash
python -m src.reporting.build_report
```

Выход:

```text
reports/anomaly_report.html
```

## Streamlit UI

Интерфейс находится в `ui/app.py` и выступает как оболочка над CLI-скриптами. Он запускает существующие модули через `subprocess`.

Функции UI:
- запускать split + train;
- запускать inference по `stream_sim.parquet`;
- строить explanations;
- строить и скачивать HTML-отчёт;
- показывать краткую статистику и top anomalies.

Запуск:

```bash
streamlit run ui/app.py
```

## Основные артефакты

После прогона пайплайна используются следующие файлы:

```text
data/processed/user_day_features.parquet
data/processed/train.parquet
data/processed/val.parquet
data/processed/calib.parquet
data/processed/test.parquet
data/processed/stream_sim.parquet
models/scaler.joblib
models/autoencoder_model.pt
models/threshold.json
reports/test_evaluation.csv
reports/inference_results.csv
reports/anomaly_explanations.csv
reports/anomaly_report.html
```
