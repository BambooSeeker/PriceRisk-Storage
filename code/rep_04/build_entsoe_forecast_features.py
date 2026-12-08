"""Build the Schreyer ENTSO-E day-ahead forecast feature family.

Only files acquired through the author's forecast calls are admitted. Actual
load, actual generation, and ex-post residual-load fields are never read here.
Source gaps remain missing and are reported; the script performs no imputation.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "data" / "interim" / "rep_04" / "entsoe_hourly"
OUTPUT = ROOT / "data" / "processed" / "rep_04" / "entsoe_day_ahead_forecasts.parquet"
AUDIT = ROOT / "results" / "rep_04" / "entsoe_day_ahead_feature_audit.json"
START = pd.Timestamp("2018-01-01T00:00:00Z")
END_EXCLUSIVE = pd.Timestamp("2024-01-01T00:00:00Z")
INDEX = pd.date_range(START, END_EXCLUSIVE, freq="h", inclusive="left")
ZONE_SOURCE = {
    "BE": "BE",
    "FR": "FR",
    "PT": "PT",
    "ES": "ES",
    "DE_LU": "DE_STITCHED",
    "IT_NORD": "IT_NORD",
}
MAIN_ZONES = ("FR", "ES")
YEARS = range(2018, 2024)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_product(product: str, source_zone: str) -> tuple[pd.DataFrame, list[Path]]:
    paths = [SOURCE_ROOT / product / source_zone / f"{year}.parquet" for year in YEARS]
    existing = [path for path in paths if path.is_file()]
    if not existing:
        return pd.DataFrame(index=INDEX), []
    frames = [pd.read_parquet(path) for path in existing]
    frame = pd.concat(frames).sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{product}/{source_zone}: expected timezone-aware DatetimeIndex")
    frame.index = frame.index.tz_convert("UTC")
    if frame.index.duplicated().any():
        raise ValueError(f"{product}/{source_zone}: duplicate UTC timestamps")
    return frame.reindex(INDEX), existing


def require_column(frame: pd.DataFrame, column: str, identity: str) -> pd.Series:
    if column not in frame:
        raise ValueError(f"{identity}: source column {column!r} is absent")
    return pd.to_numeric(frame[column], errors="coerce")


def wind_forecast(renewables: pd.DataFrame) -> pd.Series:
    components = [
        pd.to_numeric(renewables[column], errors="coerce")
        for column in ("Wind Onshore", "Wind Offshore")
        if column in renewables
    ]
    if not components:
        return pd.Series(float("nan"), index=renewables.index)
    # Matches the author's FR aggregation where a missing component is treated
    # as zero, but both components missing remains missing.
    return pd.concat(components, axis=1).sum(axis=1, min_count=1)


def missing_ranges(series: pd.Series) -> list[dict[str, object]]:
    missing = series.index[series.isna()]
    if len(missing) == 0:
        return []
    groups = missing.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum()
    return [
        {
            "start": part.iloc[0].isoformat(),
            "end": part.iloc[-1].isoformat(),
            "hours": int(len(part)),
        }
        for _, part in missing.to_series().groupby(groups)
    ]


def build() -> tuple[pd.DataFrame, dict[str, object]]:
    output = pd.DataFrame(index=INDEX)
    output.index.name = "timestamp"
    sources: list[dict[str, object]] = []

    for paper_zone, source_zone in ZONE_SOURCE.items():
        load, load_paths = read_product("load_forecast", source_zone)
        renewables, renewable_paths = read_product("wind_solar_forecast", source_zone)
        load_da = require_column(load, "Forecasted Load", f"load_da_{paper_zone}")
        solar_da = require_column(renewables, "Solar", f"solar_da_{paper_zone}")
        wind_da = wind_forecast(renewables)

        # The paper defines residual load only from day-ahead forecast products.
        # min_count=1 prevents an entirely absent renewable record becoming zero.
        renewable_da = pd.concat([solar_da, wind_da], axis=1).sum(axis=1, min_count=1)
        output[f"rl_{paper_zone}"] = load_da - renewable_da
        if paper_zone in MAIN_ZONES:
            output[f"load_da_{paper_zone}"] = load_da
            output[f"solar_da_{paper_zone}"] = solar_da
            output[f"wind_da_{paper_zone}"] = wind_da

        for product, paths, columns in (
            ("load_forecast", load_paths, list(map(str, load.columns))),
            ("wind_solar_forecast", renewable_paths, list(map(str, renewables.columns))),
        ):
            sources.append(
                {
                    "paper_zone": paper_zone,
                    "source_zone": source_zone,
                    "product": product,
                    "source_columns": columns,
                    "files": [
                        {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                        for path in paths
                    ],
                }
            )

    expected_columns = [
        "rl_BE", "rl_FR", "rl_PT", "rl_ES", "rl_DE_LU", "rl_IT_NORD",
        "load_da_FR", "solar_da_FR", "wind_da_FR",
        "load_da_ES", "solar_da_ES", "wind_da_ES",
    ]
    output = output[expected_columns]
    coverage = {
        column: {
            "observed_hours": int(output[column].notna().sum()),
            "missing_hours": int(output[column].isna().sum()),
            "missing_ranges": missing_ranges(output[column]),
        }
        for column in output
    }
    audit = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "paper_evidence": "SCM/notebooks/01_get_data.ipynb cells 12, 16, 47-49",
        "source_boundary": "data/interim/rep_04/entsoe_hourly/{load_forecast,wind_solar_forecast} only",
        "forbidden_sources": [
            "actual load", "actual wind generation", "actual solar generation",
            "renewable_generation_expost_mw", "residual_load_expost_mw",
        ],
        "formula": "rl_ZONE = Forecasted Load - Solar forecast - Wind Onshore forecast - Wind Offshore forecast",
        "missing_policy": "no interpolation; an entirely missing renewable forecast record remains NaN",
        "coverage": {"start": START.isoformat(), "end_exclusive": END_EXCLUSIVE.isoformat()},
        "rows": int(len(output)),
        "duplicate_timestamps": int(output.index.duplicated().sum()),
        "columns": expected_columns,
        "column_coverage": coverage,
        "sources": sources,
    }
    return output, audit


def main() -> int:
    frame, audit = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUTPUT)
    audit["output"] = str(OUTPUT.relative_to(ROOT))
    audit["output_sha256"] = sha256(OUTPUT)
    audit["output_bytes"] = OUTPUT.stat().st_size
    AUDIT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": audit["output"],
                "rows": audit["rows"],
                "duplicate_timestamps": audit["duplicate_timestamps"],
                "output_sha256": audit["output_sha256"],
                "missing_hours": {
                    column: values["missing_hours"]
                    for column, values in audit["column_coverage"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
