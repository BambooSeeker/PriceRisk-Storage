"""Build the REP-04 EU ETS controls using the authors' fixed conversion."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "rep_04" / "world_bank" / "carbon-prices.csv"
OUTPUT = ROOT / "data" / "processed" / "rep_04" / "world_bank_carbon_price.parquet"
AUDIT = ROOT / "results" / "rep_04" / "world_bank_carbon_price_audit.json"
START = pd.Timestamp("2018-01-01T00:00:00Z")
END = pd.Timestamp("2023-12-31T23:00:00Z")
EXPECTED_INDEX = pd.date_range(START, END, freq="h", name="timestamp")
AUTHOR_USD_TO_EUR = 0.93


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_author_carbon_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=None, engine="python", dtype=str)
    if {"Category", "EU ETS"}.issubset(frame.columns):
        categories = frame["Category"]
        raw_values = frame["EU ETS"].str.replace(",", ".", regex=False)
        input_layout = "author_wide_export"
    elif {"initiative", "year", "price_usd_per_tco2e"}.issubset(frame.columns):
        eu_ets = frame.loc[frame["initiative"].eq("EU ETS")].copy()
        if eu_ets.empty:
            raise ValueError("World Bank long export contains no EU ETS rows")
        categories = eu_ets["year"]
        raw_values = eu_ets["price_usd_per_tco2e"]
        input_layout = "pinned_world_bank_long_mirror"
    else:
        expected = "Category/EU ETS or initiative/year/price_usd_per_tco2e"
        raise ValueError(f"World Bank export lacks supported columns: {expected}")
    timestamp = pd.to_datetime(categories.astype(str), errors="raise").dt.tz_localize("UTC")
    values = pd.to_numeric(raw_values, errors="raise")
    annual = pd.Series(values.to_numpy() * AUTHOR_USD_TO_EUR, index=timestamp, name="EU ETS").sort_index()
    if annual.index.has_duplicates:
        raise ValueError("World Bank EU ETS series contains duplicate Category dates")
    output = annual.resample("1h").ffill().reindex(EXPECTED_INDEX)
    result = pd.DataFrame({"carbon_price_FR": output, "carbon_price_ES": output}, index=EXPECTED_INDEX)
    result.attrs["input_layout"] = input_layout
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RAW)
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    output = parse_author_carbon_csv(args.input)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT)
    report = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "author_method": "Zenodo v0.1.0 SCM/notebooks/01_get_data.ipynb cell 24",
        "conversion": "EU ETS source value * 0.93 fixed author USD/EUR rate dated 2024-05-07",
        "input_layout": output.attrs["input_layout"],
        "source": str(args.input.relative_to(ROOT)),
        "source_sha256": sha256(args.input),
        "coverage": {column: int(output[column].notna().sum()) for column in output},
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT),
    }
    AUDIT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
