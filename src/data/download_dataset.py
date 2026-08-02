"""
Загрузка датасета CERT Insider Threat Test Dataset (release r4.2) с Figshare/KiltHub.

Источник: https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247
(Lindauer, B. (2020). Insider Threat Test Dataset. Carnegie Mellon University.
 https://doi.org/10.1184/R1/12841247.v1)

"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import tarfile
from pathlib import Path
from typing import Optional

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(PROJECT_ROOT / "logs" / "download_dataset.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("download_dataset")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_checksums(checksums_path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if not checksums_path.exists():
        return result
    with open(checksums_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                digest, fname = parts[0], parts[-1]
                result[Path(fname).name] = digest
    return result


def download_file(
    url: str,
    dest: Path,
    chunk_size: int = 1 << 20,
    timeout: int = 60,
    max_retries: int = 5,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")

    attempt = 0
    while attempt < max_retries:
        attempt += 1
        resume_pos = tmp_dest.stat().st_size if tmp_dest.exists() else 0
        headers = {"Range": f"bytes={resume_pos}-"} if resume_pos > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code == 416:
                    logger.info("Файл %s загружен ранее.", dest.name)
                    break
                r.raise_for_status()
                total = r.headers.get("Content-Length")
                total_size = int(total) + resume_pos if total else None
                mode = "ab" if resume_pos > 0 else "wb"
                downloaded = resume_pos
                with open(tmp_dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size:
                            pct = downloaded / total_size * 100
                            print(
                                f"\r  {dest.name}: {downloaded/1e6:,.1f} MB / "
                                f"{total_size/1e6:,.1f} MB ({pct:.1f}%)",
                                end="",
                                flush=True,
                            )
                print()
            tmp_dest.rename(dest)
            logger.info("Загрузка завершена: %s", dest)
            return
        except (requests.exceptions.RequestException, ConnectionError) as e:
            logger.warning(
                "Ошибка загрузки %s (попытка %d/%d): %s", dest.name, attempt, max_retries, e
            )
    if not dest.exists():
        raise RuntimeError(f"Не удалось загрузить файл {dest.name} после {max_retries} попыток.")


def verify_checksum(path: Path, expected_sha256: Optional[str]) -> bool:
    if not expected_sha256:
        logger.warning("Контрольная сумма для %s не указана - проверка пропущена.", path.name)
        return True
    logger.info("Проверка SHA-256 для %s ...", path.name)
    actual = sha256_of_file(path)
    ok = actual.lower() == expected_sha256.lower()
    if ok:
        logger.info("Контрольная сумма совпадает (%s)", path.name)
    else:
        logger.error(
            "MISMATCH для %s: ожидалось %s, получено %s", path.name, expected_sha256, actual
        )
    return ok


def extract_tar_bz2(archive_path: Path, extract_to: Path) -> None:
    logger.info("Распаковка %s в %s ...", archive_path.name, extract_to)
    extract_to.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:bz2") as tf:
        tf.extractall(path=extract_to)
    logger.info("Распаковка завершена: %s", archive_path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка датасета CERT r4.2")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Скачать только один файл из dataset.files (по имени), например r4.2.tar.bz2",
    )
    parser.add_argument(
        "--skip-extract", action="store_true", help="Не распаковывать .tar.bz2 после загрузки"
    )
    args = parser.parse_args()

    config = load_config()
    ds_cfg = config["dataset"]
    raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"]
    dl_cfg = config["download"]

    urls: dict[str, str] = ds_cfg["download_urls"]
    expected_checksums: dict[str, Optional[str]] = ds_cfg.get("expected_sha256", {}) or {}

    targets = {args.only: urls[args.only]} if args.only else urls

    checksums_file = raw_dir / "CHECKSUMS-sha256.txt"

    for fname, url in targets.items():
        dest = raw_dir / fname
        if dest.exists():
            logger.info("Файл уже существует, пропуск загрузки: %s", dest)
        else:
            logger.info("Загрузка %s - %s", fname, url)
            download_file(
                url,
                dest,
                chunk_size=dl_cfg["chunk_size_bytes"],
                timeout=dl_cfg["timeout_sec"],
                max_retries=dl_cfg["max_retries"],
            )

    if checksums_file.exists():
        parsed = parse_sha256_checksums(checksums_file)
        for fname in targets:
            expected = expected_checksums.get(fname) or parsed.get(fname)
            dest = raw_dir / fname
            if dest.exists() and dest.suffix != ".txt":
                verify_checksum(dest, expected)

    if not args.skip_extract:
        for fname in targets:
            if fname.endswith(".tar.bz2"):
                archive = raw_dir / fname
                subdir_name = fname.replace(".tar.bz2", "")
                extract_to = raw_dir / subdir_name
                if extract_to.exists() and any(extract_to.iterdir()):
                    logger.info("Каталог %s уже содержит данные, распаковка пропущена.", extract_to)
                    continue
                extract_tar_bz2(archive, extract_to)

    logger.info("Данные находятся в: %s", raw_dir)


if __name__ == "__main__":
    main()
