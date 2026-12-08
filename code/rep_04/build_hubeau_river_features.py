"""Rebuild the French river fields used by the REP-04 author notebook.

The implementation deliberately follows SCM/notebooks/01_get_data.ipynb:
select stations by the authors' nine case-sensitive river labels, aggregate
temperature hourly, select QmnJ daily flow, convert L/s to m3/s, and average
first within river and then across rivers. Source responses are cached so an
interrupted public-API run can resume without repeating completed requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "rep_04" / "hubeau"
OUTPUT = ROOT / "data" / "processed" / "rep_04" / "hubeau_river_hourly.parquet"
AUDIT = ROOT / "results" / "rep_04" / "hubeau_river_audit.json"
START = pd.Timestamp("2018-01-01T00:00:00Z")
END = pd.Timestamp("2023-12-31T23:00:00Z")
TEMP_STATIONS_URL = "https://hubeau.eaufrance.fr/api/v1/temperature/station"
TEMP_OBS_URL = "https://hubeau.eaufrance.fr/api/v1/temperature/chronique"
FLOW_STATIONS_URL = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/referentiel/sites"
FLOW_OBS_URL = "https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab"

RIVER_MAP = {
    "La Seine": "seine",
    "La Garonne": "garonne",
    "la Loire": "loire",
    "La Moselle": "mosel",
    "La Meuse": "maas",
    "Le Rh\u00f4ne": "rhone",
    "Le Rhin": "rhein",
    "la Vienne": "vienne",
    "La Dordogne": "dordogne",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_json(
    url: str,
    params: dict[str, Any],
    cache_path: Path,
    *,
    attempts: int = 8,
) -> dict[str, Any]:
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and "data" in cached:
                return cached
        except (OSError, json.JSONDecodeError):
            # An interrupted write can leave a truncated cache; refresh it.
            pass
        try:
            cache_path.unlink()
        except FileNotFoundError:
            pass
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "REP-04-academic-replication/1.0"}
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=120)
            if response.status_code not in (200, 206):
                raise requests.HTTPError(
                    f"Hub'Eau returned HTTP {response.status_code}: {response.text[:300]}"
                )
            payload = response.json()
            if "data" not in payload:
                raise ValueError("Hub'Eau response has no data member")
            cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            return payload
        except (requests.RequestException, ValueError, json.JSONDecodeError) as error:
            last_error = error
            if attempt == attempts - 1:
                break
            time.sleep(min(30.0, (2**attempt) + random.random()))
    raise RuntimeError(f"failed Hub'Eau request after {attempts} attempts: {url}") from last_error


def fetch_reference_pages(url: str, stem: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    page = 1
    while True:
        payload = fetch_json(
            url,
            {"size": 1000, "page": page},
            RAW / "reference" / f"{stem}_page_{page:03d}.json",
        )
        data = payload["data"]
        if not data:
            break
        rows.extend(data)
        count = payload.get("count")
        if count is not None and len(rows) >= int(count):
            break
        page += 1
    return rows


def stations_by_river(
    rows: list[dict[str, Any]], code_key: str
) -> dict[str, list[str]]:
    selected: dict[str, list[str]] = {}
    for author_label, short_name in RIVER_MAP.items():
        codes = {
            str(row[code_key])
            for row in rows
            if row.get("libelle_cours_eau")
            and author_label in str(row["libelle_cours_eau"])
            and row.get(code_key)
        }
        selected[short_name] = sorted(codes)
    return selected


def parse_temperature(payload: dict[str, Any], station: str) -> pd.Series | None:
    rows = payload["data"]
    if not rows:
        return None
    frame = pd.json_normalize(rows)
    required = {"date_mesure_temp", "heure_mesure_temp", "resultat"}
    if not required.issubset(frame.columns):
        raise ValueError(f"temperature payload for {station} lacks {sorted(required)}")
    naive = pd.to_datetime(
        frame["date_mesure_temp"].astype(str) + frame["heure_mesure_temp"].astype(str),
        format="%Y-%m-%d%H:%M:%S",
        errors="raise",
    )
    frame.index = naive.dt.tz_localize(
        "Europe/Paris", nonexistent="NaT", ambiguous="NaT"
    ).dt.tz_convert("UTC")
    frame = frame[~frame.index.isna()]
    frame = frame[~frame.index.duplicated(keep="first")]
    values = pd.to_numeric(frame["resultat"], errors="coerce")
    values.index = frame.index
    series = values.resample("1h").mean()
    series.name = station
    return series


def parse_flow(payload: dict[str, Any], station: str) -> pd.Series | None:
    rows = [row for row in payload["data"] if row.get("grandeur_hydro_elab") == "QmnJ"]
    if not rows:
        return None
    frame = pd.json_normalize(rows)
    required = {"date_obs_elab", "resultat_obs_elab"}
    if not required.issubset(frame.columns):
        raise ValueError(f"flow payload for {station} lacks {sorted(required)}")
    naive = pd.to_datetime(frame["date_obs_elab"], format="%Y-%m-%d", errors="raise")
    frame.index = naive.dt.tz_localize(
        "Europe/Paris", nonexistent="NaT", ambiguous="NaT"
    ).dt.tz_convert("UTC")
    frame = frame[~frame.index.isna()]
    frame = frame[~frame.index.duplicated(keep="first")]
    values = pd.to_numeric(frame["resultat_obs_elab"], errors="coerce") / 1000.0
    values.index = frame.index
    series = values.resample("1h").ffill()
    series.name = station
    return series


def temperature_task(station: str, year: int) -> tuple[str, int, pd.Series | None, Path]:
    path = RAW / "temperature" / str(year) / f"{station}.json"
    payload = fetch_json(
        TEMP_OBS_URL,
        {
            "code_station": station,
            "date_debut_mesure": f"{year}-01-01",
            "date_fin_mesure": f"{year + 1}-01-01",
            "size": 20000,
        },
        path,
    )
    return station, year, parse_temperature(payload, station), path


def flow_task(station: str) -> tuple[str, pd.Series | None, Path]:
    path = RAW / "flow" / f"{station}.json"
    payload = fetch_json(
        FLOW_OBS_URL,
        {
            "code_entite": station,
            "date_debut_obs_elab": "2018-01-01",
            "date_fin_obs_elab": "2024-01-01",
            "grandeur_hydro": "Q",
            "size": 20000,
        },
        path,
    )
    return station, parse_flow(payload, station), path


def aggregate_by_river(
    observations: dict[str, pd.Series],
    selections: dict[str, list[str]],
    index: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.Series]:
    river_frame = pd.DataFrame(index=index)
    for river, stations in selections.items():
        available = [observations[station].rename(station) for station in stations if station in observations]
        if available:
            station_frame = pd.concat(available, axis=1).reindex(index)
            river_frame[river] = station_frame.mean(axis=1, skipna=True)
        else:
            river_frame[river] = pd.NA
    overall = river_frame.mean(axis=1, skipna=True)
    return river_frame, overall


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("REP04_HUBEAU_WORKERS", "4"))
    )
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        raise ValueError("--workers must be between 1 and 8")

    temp_reference = fetch_reference_pages(TEMP_STATIONS_URL, "temperature_stations")
    flow_reference = fetch_reference_pages(FLOW_STATIONS_URL, "flow_sites")
    temp_selected = stations_by_river(temp_reference, "code_station")
    flow_selected = stations_by_river(flow_reference, "code_site")
    if any(not stations for stations in temp_selected.values()):
        raise AssertionError("at least one author river has no matching temperature station")
    if any(not stations for stations in flow_selected.values()):
        raise AssertionError("at least one author river has no matching flow station")

    temp_by_station_year: dict[str, list[pd.Series]] = {}
    temp_raw_paths: list[Path] = []
    temp_tasks = [
        (station, year)
        for stations in temp_selected.values()
        for station in stations
        for year in range(2017, 2024)
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(temperature_task, station, year) for station, year in temp_tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            station, _year, series, path = future.result()
            temp_raw_paths.append(path)
            if series is not None:
                temp_by_station_year.setdefault(station, []).append(series)
            if completed % 25 == 0 or completed == len(futures):
                print(f"temperature requests: {completed}/{len(futures)}")
    temp_observations = {
        station: pd.concat(series_list).sort_index().loc[lambda x: ~x.index.duplicated(keep="first")]
        for station, series_list in temp_by_station_year.items()
    }

    flow_observations: dict[str, pd.Series] = {}
    flow_raw_paths: list[Path] = []
    flow_stations = sorted({station for stations in flow_selected.values() for station in stations})
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(flow_task, station) for station in flow_stations]
        for completed, future in enumerate(as_completed(futures), start=1):
            station, series, path = future.result()
            flow_raw_paths.append(path)
            if series is not None:
                flow_observations[station] = series
            if completed % 25 == 0 or completed == len(futures):
                print(f"flow requests: {completed}/{len(futures)}")

    index = pd.date_range(START, END, freq="h")
    temp_rivers, temp_mean = aggregate_by_river(temp_observations, temp_selected, index)
    flow_rivers, flow_mean = aggregate_by_river(flow_observations, flow_selected, index)
    output = pd.DataFrame(
        {"river_temp_FR": temp_mean, "river_flow_mean_FR": flow_mean}, index=index
    )
    output.index.name = "timestamp"
    if len(output) != 52_584 or output.index.has_duplicates:
        raise AssertionError("French river output must be a unique 52,584-hour panel")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT)
    temp_reference_paths = sorted((RAW / "reference").glob("temperature_stations_page_*.json"))
    flow_reference_paths = sorted((RAW / "reference").glob("flow_sites_page_*.json"))
    report = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "author_method": "Zenodo v0.1.0 SCM/notebooks/01_get_data.ipynb cells 34-38",
        "source_urls": {
            "temperature_stations": TEMP_STATIONS_URL,
            "temperature_observations": TEMP_OBS_URL,
            "flow_stations": FLOW_STATIONS_URL,
            "flow_observations": FLOW_OBS_URL,
        },
        "selection_rule": "authors' nine case-sensitive river-name substrings",
        "temperature_rule": "hourly station observations; mean stations within river; mean nine rivers",
        "flow_rule": "QmnJ daily mean only; Europe/Paris to UTC; hourly forward fill; divide L/s by 1000; mean stations within river; mean nine rivers",
        "missing_rule": "no interpolation; pandas mean skips unavailable stations/rivers at each timestamp",
        "temperature_reference_rows": len(temp_reference),
        "flow_reference_rows": len(flow_reference),
        "temperature_stations_selected": {key: len(value) for key, value in temp_selected.items()},
        "flow_stations_selected": {key: len(value) for key, value in flow_selected.items()},
        "temperature_request_count": len(temp_tasks),
        "temperature_stations_with_data": len(temp_observations),
        "flow_request_count": len(flow_stations),
        "flow_stations_with_qmnj": len(flow_observations),
        "coverage": {
            column: {
                "observed_hours": int(output[column].notna().sum()),
                "missing_hours": int(output[column].isna().sum()),
                "first_valid": str(output[column].first_valid_index()),
                "last_valid": str(output[column].last_valid_index()),
            }
            for column in output.columns
        },
        "river_coverage": {
            "temperature": {column: int(temp_rivers[column].notna().sum()) for column in temp_rivers},
            "flow": {column: int(flow_rivers[column].notna().sum()) for column in flow_rivers},
        },
        "raw_files": {
            "reference": [
                {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                for path in temp_reference_paths + flow_reference_paths
            ],
            "temperature_count": len(temp_raw_paths),
            "flow_count": len(flow_raw_paths),
        },
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT),
    }
    AUDIT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": report["output"], "coverage": report["coverage"], "sha256": report["output_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
