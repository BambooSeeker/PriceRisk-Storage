"""Rebuild the REP-04 calendrical fields from the authors' cited sources."""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "rep_04" / "calendars"
OUTPUT = ROOT / "data" / "processed" / "rep_04" / "author_calendar_hourly.parquet"
AUDIT = ROOT / "results" / "rep_04" / "author_calendar_audit.json"
START = pd.Timestamp("2018-01-01T00:00:00Z")
END = pd.Timestamp("2023-12-31T23:00:00Z")
FR_URL = "https://etalab.github.io/jours-feries-france-data/csv/jours_feries_metropole.csv"
ES_URL = "https://www.officeholidays.com/countries/spain/{year}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "REP-04-replication/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read()
            if not payload:
                raise ValueError(f"empty response from {url}")
            return payload
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def acquire_sources() -> tuple[Path, list[Path]]:
    RAW.mkdir(parents=True, exist_ok=True)
    fr_path = RAW / "jours_feries_metropole.csv"
    if not fr_path.exists():
        fr_path.write_bytes(fetch(FR_URL))

    es_paths = []
    for year in range(START.year, END.year + 1):
        path = RAW / f"officeholidays_spain_{year}.html"
        if not path.exists():
            path.write_bytes(fetch(ES_URL.format(year=year)))
        es_paths.append(path)
    return fr_path, es_paths


def read_fr_holidays(path: Path) -> pd.DatetimeIndex:
    frame = pd.read_csv(path)
    required = {"date", "zone"}
    if not required.issubset(frame.columns):
        raise ValueError(f"French holiday source lacks {sorted(required)}")
    frame = frame[frame["zone"] == "Métropole"]
    dates = pd.to_datetime(frame["date"], errors="raise")
    dates = dates[(dates.dt.year >= START.year) & (dates.dt.year <= END.year)]
    return pd.DatetimeIndex(dates.drop_duplicates().sort_values())


def read_es_holidays(paths: list[Path]) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    records = []
    for path in paths:
        year = int(path.stem.rsplit("_", 1)[-1])
        tables = pd.read_html(io.StringIO(path.read_text(encoding="utf-8")))
        candidates = [table for table in tables if {"Date", "Holiday Name", "Type"}.issubset(table.columns)]
        if len(candidates) != 1:
            raise ValueError(f"expected one Office Holidays table in {path}")
        table = candidates[0].copy()
        table["year"] = year
        table["date_parsed"] = pd.to_datetime(
            table["Date"].astype(str) + f" {year}", format="%b %d %Y", errors="raise"
        )
        records.append(table)
    raw = pd.concat(records, ignore_index=True)
    dates = pd.DatetimeIndex(raw["date_parsed"].drop_duplicates().sort_values())
    return dates, raw


def build_calendar(fr_dates: pd.DatetimeIndex, es_dates: pd.DatetimeIndex) -> pd.DataFrame:
    # This reproduces the author notebook: the common calendar is generated in
    # Europe/Madrid local time and only then converted to the UTC analysis key.
    start_local = START.tz_convert("Europe/Madrid") - pd.Timedelta(days=1)
    end_local = END.tz_convert("Europe/Madrid")
    local_index = pd.date_range(start_local, end_local, freq="h")
    frame = pd.DataFrame(index=local_index)
    local_dates = pd.Index(frame.index.date)
    weekends = frame.index.weekday.isin([5, 6])
    fr_days = set(fr_dates.date)
    es_days = set(es_dates.date)
    frame["isworkingday_FR"] = ~(weekends | local_dates.isin(fr_days))
    frame["isworkingday_ES"] = ~(weekends | local_dates.isin(es_days))
    frame["year"] = frame.index.year
    day_of_year = frame.index.dayofyear
    hour = frame.index.hour
    frame["hour_sin"] = (hour * (2.0 * math.pi / 24)).map(math.sin)
    frame["hour_cos"] = (hour * (2.0 * math.pi / 24)).map(math.cos)
    frame["day_of_year_sin"] = ((day_of_year - 1) * (2.0 * math.pi / 365)).map(math.sin)
    frame["day_of_year_cos"] = ((day_of_year - 1) * (2.0 * math.pi / 365)).map(math.cos)
    frame.index = frame.index.tz_convert("UTC")
    frame = frame.loc[START:END]
    frame.index.name = "timestamp"
    return frame


def main() -> int:
    fr_path, es_paths = acquire_sources()
    fr_dates = read_fr_holidays(fr_path)
    es_dates, es_raw = read_es_holidays(es_paths)
    calendar = build_calendar(fr_dates, es_dates)
    if len(calendar) != 52_584 or calendar.index.has_duplicates or calendar.isna().any().any():
        raise AssertionError("calendar must be a complete unique 52,584-hour panel")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    calendar.to_parquet(OUTPUT)
    report = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "author_method": "SCM/notebooks/01_get_data.ipynb in Zenodo v0.1.0",
        "timezone_rule": "Europe/Madrid hourly calendar; FR/ES local holidays and weekends; convert index to UTC",
        "cyclic_rule": "author 24-hour and fixed 365-day sine/cosine formulas",
        "sources": [
            {"url": FR_URL, "path": str(fr_path.relative_to(ROOT)), "sha256": sha256(fr_path)},
            *[
                {"url": ES_URL.format(year=year), "path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                for year, path in zip(range(START.year, END.year + 1), es_paths)
            ],
        ],
        "source_drift_note": "The archived author inputs were not deposited. France uses the current official data.gouv-backed Metropole CSV; Spain re-downloads the cited Office Holidays annual tables. Values are reconstructed, not claimed byte-identical to author raw files.",
        "fr_unique_holiday_dates": len(fr_dates),
        "es_unique_holiday_dates": len(es_dates),
        "es_rows_by_type": {str(key): int(value) for key, value in es_raw["Type"].value_counts(dropna=False).items()},
        "rows": len(calendar),
        "missing_cells": int(calendar.isna().sum().sum()),
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT),
    }
    AUDIT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": report["output"], "rows": report["rows"], "sha256": report["output_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
