"""Build author-compatible REP-04 weekly hydro-storage filling features."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "rep_04" / "entsoe" / "hydro_storage"
PATCH_ROOT = ROOT / "data" / "raw" / "rep_04" / "entsoe" / "hydro_storage_patches"
OUTPUT = ROOT / "data" / "processed" / "rep_04" / "entsoe_hydro_storage_hourly.parquet"
AUDIT = ROOT / "results" / "rep_04" / "entsoe_hydro_storage_audit.json"
START = pd.Timestamp("2018-01-01T00:00:00Z")
END_EXCLUSIVE = pd.Timestamp("2024-01-01T00:00:00Z")
INDEX = pd.date_range(START, END_EXCLUSIVE, freq="h", inclusive="left")
ZONES = ("FR", "ES")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def weekly_values(paths: list[Path]) -> tuple[pd.Series, dict[str, object]]:
    records: list[pd.DataFrame] = []
    off_grid_rows: list[dict[str, object]] = []
    for path in paths:
        frame = pd.read_parquet(path)
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError(f"{path}: expected timezone-aware DatetimeIndex")
        if frame.shape[1] != 1:
            raise ValueError(f"{path}: expected one hydro-storage value column")
        local = frame.index.tz_convert("Europe/Paris")
        monday_midnight = (
            (local.weekday == 0) & (local.hour == 0) & (local.minute == 0)
        )
        for timestamp, value in zip(frame.index[~monday_midnight], frame.iloc[~monday_midnight, 0]):
            off_grid_rows.append(
                {
                    "timestamp_utc": timestamp.isoformat(),
                    "value": None if pd.isna(value) else float(value),
                    "source_path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                }
            )
        frame = frame.iloc[monday_midnight]
        local = local[monday_midnight]
        iso = local.isocalendar()
        records.append(
            pd.DataFrame(
                {
                    "iso_year": iso["year"].to_numpy(dtype=int),
                    "iso_week": iso["week"].to_numpy(dtype=int),
                    "value": pd.to_numeric(frame.iloc[:, 0], errors="coerce").to_numpy(),
                    "source_path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                }
            )
        )
    if not records:
        return pd.Series(dtype=float), {
            "duplicate_week_rows": 0,
            "off_grid_rows_dropped": off_grid_rows,
            "conflicting_weeks": [],
        }

    raw = pd.concat(records, ignore_index=True)
    grouped = raw.groupby(["iso_year", "iso_week"], sort=True, dropna=False)
    conflicts = [
        {"iso_year": int(year), "iso_week": int(week), "values": sorted(map(float, values.dropna().unique()))}
        for (year, week), values in grouped["value"]
        if values.dropna().nunique() > 1
    ]
    if conflicts:
        raise ValueError(f"conflicting values for duplicated ISO weeks: {conflicts[:5]}")
    deduplicated = grouped["value"].first()
    diagnostics = {
        "raw_week_rows": int(len(raw)),
        "unique_iso_weeks": int(len(deduplicated)),
        "duplicate_week_rows": int(len(raw) - len(deduplicated)),
        "off_grid_rows_dropped": off_grid_rows,
        "conflicting_weeks": conflicts,
    }
    return deduplicated, diagnostics


def expand_author_weeks(weekly: pd.Series) -> pd.Series:
    """Match the author notebook: ISO Monday 00:00 UTC repeated for 168 hours."""
    pieces: list[pd.Series] = []
    for (iso_year, iso_week), value in weekly.items():
        monday = pd.Timestamp.fromisocalendar(int(iso_year), int(iso_week), 1).tz_localize("UTC")
        hours = pd.date_range(monday, periods=168, freq="h")
        pieces.append(pd.Series(float(value), index=hours))
    if not pieces:
        return pd.Series(index=INDEX, dtype=float)
    hourly = pd.concat(pieces).sort_index()
    duplicates = hourly.index.duplicated(keep=False)
    if duplicates.any():
        duplicate_values = hourly[duplicates].groupby(level=0).nunique(dropna=False)
        if duplicate_values.gt(1).any():
            raise ValueError("conflicting hourly values after ISO-week expansion")
        hourly = hourly[~hourly.index.duplicated(keep="first")]
    return hourly.reindex(INDEX)


def missing_ranges(series: pd.Series) -> list[dict[str, object]]:
    missing = series.index[series.isna()]
    if len(missing) == 0:
        return []
    groups = missing.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum()
    return [
        {"start": part.iloc[0].isoformat(), "end": part.iloc[-1].isoformat(), "hours": int(len(part))}
        for _, part in missing.to_series().groupby(groups)
    ]


def main() -> int:
    output = pd.DataFrame(index=INDEX)
    output.index.name = "timestamp"
    records: list[dict[str, object]] = []
    for zone in ZONES:
        paths = sorted((RAW / zone).glob("*.parquet")) + sorted(
            (PATCH_ROOT / zone).glob("*.parquet")
        )
        weekly, diagnostics = weekly_values(paths)
        hourly = expand_author_weeks(weekly)
        column = f"filling_rate_{zone}"
        output[column] = hourly
        records.append(
            {
                "zone": zone,
                "source_files": [
                    {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for path in paths
                ],
                **diagnostics,
                "observed_hours": int(hourly.notna().sum()),
                "missing_hours": int(hourly.isna().sum()),
                "missing_ranges": missing_ranges(hourly),
            }
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT)
    report = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "paper_evidence": "SCM/notebooks/01_get_data.ipynb cell 14",
        "transformation": "retain source rows mapping to Europe/Paris Monday 00:00; drop and audit DST off-grid duplicates; derive ISO year/week; deduplicate agreeing weeks; ISO Monday 00:00 UTC; repeat 168 hours",
        "missing_policy": "no interpolation; absent native ISO weeks remain NA",
        "rows": int(len(output)),
        "columns": list(output.columns),
        "records": records,
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT),
    }
    AUDIT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": report["output"], "rows": report["rows"], "missing_hours": {r["zone"]: r["missing_hours"] for r in records}, "output_sha256": report["output_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
