"""Build the REP-04 MIBGAS fields from the authors' official-file rule.

The source workbooks are kept unchanged.  This script selects only
``GDAES_D+1`` from the PVB/PVB&VTP sheet, requires equal delivery endpoints,
and expands each daily auction price to its 24 UTC delivery hours.  The
Spanish cap is applied only after the uncapped series has been materialized.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "rep_04" / "MIBGAS"
OUT = ROOT / "data" / "processed" / "rep_04" / "mibgas_features.parquet"
AUDIT = ROOT / "results" / "rep_04" / "mibgas_audit.json"
START = pd.Timestamp("2018-01-01T00:00:00Z")
END = pd.Timestamp("2023-12-31T23:00:00Z")
INDEX = pd.date_range(START, END, freq="h")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_workbook(path: Path) -> tuple[pd.DataFrame, dict]:
    selected_sheet = None
    with pd.ExcelFile(path) as workbook:
        sheet_names = workbook.sheet_names
        for name in ("Trading Data", "Trading Data PVB", "Trading Data PVB&VTP"):
            if name in sheet_names:
                selected_sheet = name
                break
        if selected_sheet is None:
            raise ValueError(f"{path.name}: no author PVB sheet found")
        frame = pd.read_excel(workbook, sheet_name=selected_sheet)
    required = {"Product", "First Day Delivery", "Last Day Delivery"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path.name}: missing {sorted(required - set(frame.columns))}")
    auction_columns = [
        c for c in frame.columns
        if str(c) in {"Daily Auction Price\n[EUR/MWh]", "Auction Price\n[EUR/MWh]"}
    ]
    if len(auction_columns) != 1:
        raise ValueError(f"{path.name}: expected exactly one auction-price column, got {auction_columns}")
    price_column = auction_columns[0]
    selected = frame.loc[frame["Product"].eq("GDAES_D+1"), [
        "First Day Delivery", "Last Day Delivery", price_column
    ]].copy()
    if selected.empty:
        raise ValueError(f"{path.name}: no GDAES_D+1 rows")
    first = pd.to_datetime(selected["First Day Delivery"], utc=True, errors="raise")
    last = pd.to_datetime(selected["Last Day Delivery"], utc=True, errors="raise")
    if not (first == last).all():
        raise ValueError(f"{path.name}: first/last delivery mismatch")
    selected["timestamp"] = first.dt.floor("h")
    selected["gas_price_MIBGAS"] = pd.to_numeric(selected[price_column], errors="coerce")
    selected = selected[["timestamp", "gas_price_MIBGAS"]].drop_duplicates("timestamp", keep="first")
    selected = selected.set_index("timestamp").sort_index()
    return selected, {
        "file": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "sheet": selected_sheet,
        "price_column": str(price_column),
        "rows_product": int(len(selected)),
        "null_daily_price": int(selected["gas_price_MIBGAS"].isna().sum()),
        "first_delivery": str(selected.index.min()),
        "last_delivery": str(selected.index.max()),
    }


def apply_author_cap(series: pd.Series) -> pd.Series:
    result = series.copy()
    caps = [
        ("2022-06-01", "2022-12-31 23:00", 40.0),
        ("2023-01-01", "2023-01-31 23:00", 45.0),
        ("2023-02-01", "2023-02-28 23:00", 50.0),
        ("2023-03-01", "2023-03-31 23:00", 55.0),
        ("2023-04-01", "2023-04-30 23:00", 56.1),
        ("2023-05-01", "2023-05-31 23:00", 57.2),
        ("2023-06-01", "2023-06-30 23:00", 58.3),
        ("2023-07-01", "2023-07-31 23:00", 59.4),
        ("2023-08-01", "2023-08-31 23:00", 60.6),
        ("2023-09-01", "2023-09-30 23:00", 61.7),
        ("2023-10-01", "2023-10-31 23:00", 62.8),
        ("2023-11-01", "2023-11-30 23:00", 63.9),
        ("2023-12-01", "2023-12-31 23:00", 65.0),
    ]
    for begin, end, cap in caps:
        mask = (result.index >= pd.Timestamp(begin, tz="UTC")) & (result.index <= pd.Timestamp(end, tz="UTC"))
        result.loc[mask] = result.loc[mask].clip(upper=cap)
    return result


def main() -> int:
    paths = sorted(RAW.glob("MIBGAS_Data_*.xlsx"))
    if not paths:
        raise FileNotFoundError(f"no MIBGAS workbooks under {RAW}")
    daily_frames = []
    file_audits = []
    for path in paths:
        frame, audit = parse_workbook(path)
        daily_frames.append(frame)
        file_audits.append(audit)
    daily = pd.concat(daily_frames).sort_index()
    duplicate_days = int(daily.index.duplicated(keep="first").sum())
    daily = daily[~daily.index.duplicated(keep="first")]
    hourly = daily.reindex(INDEX)
    # Match the author notebook's per-workbook daily group ffill: populate only
    # the 23 later hours of an existing delivery date.  A missing daily auction
    # price remains missing for all 24 hours and no value crosses midnight.
    day_key = hourly.index.normalize()
    hourly["gas_price_MIBGAS"] = hourly.groupby(day_key)["gas_price_MIBGAS"].ffill()
    hourly["gas_price_ES"] = apply_author_cap(hourly["gas_price_MIBGAS"])
    hourly.index.name = "timestamp"
    if len(hourly) != 52584 or hourly.index.has_duplicates:
        raise AssertionError("MIBGAS output must be a unique 52,584-hour panel")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(OUT)
    report = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "author_method": "Zenodo v0.1.0 SCM/notebooks/01_get_data.ipynb cells 26-27",
        "source_directory": str(RAW.relative_to(ROOT)),
        "source_files": file_audits,
        "daily_duplicate_delivery_rows_removed": duplicate_days,
        "selection": "Product == GDAES_D+1; First Day Delivery == Last Day Delivery",
        "expansion": "UTC delivery date reindexed to hourly; no interpolation; source nulls retained",
        "span": {"start": str(START), "end": str(END)},
        "cap_rule": "author GAS_CAP_ES; inclusive UTC intervals; upper clipping only",
        "coverage": {
            column: {
                "observed_hours": int(hourly[column].notna().sum()),
                "missing_hours": int(hourly[column].isna().sum()),
                "min": float(hourly[column].min()) if hourly[column].notna().any() else None,
                "max": float(hourly[column].max()) if hourly[column].notna().any() else None,
            }
            for column in hourly.columns
        },
        "output": str(OUT.relative_to(ROOT)),
        "output_sha256": sha256(OUT),
    }
    AUDIT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": report["output"], "coverage": report["coverage"], "sha256": report["output_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
