"""Reconstruct French nuclear availability using the REP-04 author rules."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EVENT_COLUMNS = [
    "Publication Date/Time (UTC)",
    "Unavailable Capacity",
    "Event Start (UTC)",
    "Event Stop (UTC)",
    "Affected Asset or Unit EIC Code",
    "Type of Unavailability",
    "Event Status",
    "Affected Asset or Unit",
]
SOURCE_COLUMNS = ["Message ID", "Version", *EVENT_COLUMNS]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_event_shards(raw_dir: Path) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[pd.DataFrame] = []
    manifest: list[dict[str, object]] = []
    for path in sorted(raw_dir.glob("*.xlsx")):
        frame = pd.read_excel(path, sheet_name="ProductionUnavailability")
        missing = sorted(set(SOURCE_COLUMNS) - set(frame.columns))
        if missing:
            raise ValueError(f"{path.name} is missing columns: {missing}")
        selected = frame[SOURCE_COLUMNS].copy()
        selected["source_file"] = path.name
        frames.append(selected)
        manifest.append(
            {
                "file": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "rows": len(frame),
                "publication_min": str(frame["Publication Date/Time (UTC)"].min()),
                "publication_max": str(frame["Publication Date/Time (UTC)"].max()),
                "event_start_min": str(frame["Event Start (UTC)"].min()),
                "event_stop_max": str(frame["Event Stop (UTC)"].max()),
            }
        )
    if not frames:
        raise FileNotFoundError(f"no XLSX shards found in {raw_dir}")
    return pd.concat(frames, ignore_index=True), manifest


def select_latest_versions(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Convert an All Versions export to the latest-version source snapshot."""
    selected = events[SOURCE_COLUMNS].drop_duplicates().copy()
    selected["Version"] = pd.to_numeric(selected["Version"], errors="raise")
    selected["message_root"] = selected["Message ID"].astype(str).str.replace(
        r"_\d{3}$", "", regex=True
    )
    selected["publication"] = pd.to_datetime(
        selected["Publication Date/Time (UTC)"], utc=True
    )
    selected = selected.sort_values(["message_root", "Version", "publication"])
    latest = selected.drop_duplicates("message_root", keep="last")
    return latest, {
        "unique_source_rows": len(selected),
        "message_version_chains": selected["message_root"].nunique(),
        "superseded_revision_rows_removed": len(selected) - len(latest),
    }


def normalize_events(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply the author's status filter and exact eight-column deduplication."""
    selected = events[EVENT_COLUMNS].copy()
    input_rows = len(selected)
    dismissed = int(selected["Event Status"].eq("Dismissed").sum())
    selected = selected.loc[~selected["Event Status"].eq("Dismissed")]
    before_dedup = len(selected)
    selected = selected.drop_duplicates().sort_values("Event Start (UTC)")
    selected["start"] = pd.to_datetime(selected["Event Start (UTC)"], utc=True)
    selected["end"] = pd.to_datetime(selected["Event Stop (UTC)"], utc=True)
    selected["Unavailable Capacity"] = pd.to_numeric(
        selected["Unavailable Capacity"], errors="raise"
    )
    return selected, {
        "input_rows": input_rows,
        "dismissed_rows_removed": dismissed,
        "exact_duplicate_rows_removed": before_dedup - len(selected),
        "retained_event_revision_rows": len(selected),
    }


def aggregate_unavailability(
    events: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Match get_nuclear_unavail_rte, including its short-unplanned branch."""
    index = pd.date_range(start=start, end=end, freq="h", tz="UTC")
    output = pd.DataFrame(
        0.0,
        index=index,
        columns=["nuclear_unavail", "nuclear_unavail_unplanned"],
    )
    counters = {
        "events_processed": 0,
        "short_unplanned_under_24h": 0,
        "events_ignored_under_3h": 0,
        "events_added_to_main_total": 0,
    }
    for _, event in events.iterrows():
        start_hour = event["start"].floor("h")
        end_hour = event["end"].floor("h")
        hours = pd.date_range(start_hour, end_hour, freq="h", inclusive="left")
        counters["events_processed"] += 1
        unavailable_capacity = event["Unavailable Capacity"]
        if event["Type of Unavailability"] == "Unplanned" and len(hours) < 24:
            counters["short_unplanned_under_24h"] += 1
            overlap = hours.intersection(index)
            output.loc[overlap, "nuclear_unavail_unplanned"] += unavailable_capacity
            continue
        if len(hours) <= 2:
            counters["events_ignored_under_3h"] += 1
            continue
        overlap = hours.intersection(index)
        output.loc[overlap, "nuclear_unavail"] += unavailable_capacity
        output.loc[overlap, "nuclear_unavail_unplanned"] += unavailable_capacity
        counters["events_added_to_main_total"] += 1
    output.index.name = "timestamp"
    return output, counters


def expand_capacity(capacity_csv: Path, index: pd.DatetimeIndex) -> pd.Series:
    capacity = pd.read_csv(capacity_csv)
    required = {"Year", "Production Type", "Installed Capacity (MW)"}
    if not required.issubset(capacity.columns):
        raise ValueError(f"capacity CSV requires columns {sorted(required)}")
    nuclear = capacity.loc[capacity["Production Type"].eq("Nuclear")].copy()
    nuclear["Installed Capacity (MW)"] = pd.to_numeric(
        nuclear["Installed Capacity (MW)"].replace("n/e", 0), errors="raise"
    )
    by_year = nuclear.groupby("Year")["Installed Capacity (MW)"].first()
    missing = sorted(set(index.year) - set(by_year.index.astype(int)))
    if missing:
        raise ValueError(f"missing nuclear installed capacity years: {missing}")
    return pd.Series(index.year.map(by_year.astype(float)), index=index, name="nuclear_cap")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--capacity-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--start", default="2018-01-01T00:00:00Z")
    parser.add_argument("--end", default="2023-12-31T23:00:00Z")
    args = parser.parse_args()

    events_dir = args.events_dir if args.events_dir.is_absolute() else ROOT / args.events_dir
    capacity_csv = args.capacity_csv if args.capacity_csv.is_absolute() else ROOT / args.capacity_csv
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    audit_path = args.audit if args.audit.is_absolute() else ROOT / args.audit
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)

    raw_events, shards = read_event_shards(events_dir)
    latest_events, version_audit = select_latest_versions(raw_events)
    events, normalization = normalize_events(latest_events)
    unavailable, counters = aggregate_unavailability(events, start, end)
    capacity = expand_capacity(capacity_csv, unavailable.index)
    result = unavailable.join(capacity)
    result["nuclear_avail"] = result["nuclear_cap"] - result["nuclear_unavail"]
    result["nuclear_avail_unplanned"] = (
        result["nuclear_cap"] - result["nuclear_unavail_unplanned"]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path)

    audit = {
        "experiment_id": "REP-04",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "RTE Inside Information Platform Production Unavailability; ENTSO-E installed generation capacity",
        "author_rule_source": "Schreyer v0.1.0 SCM/notebooks/01_get_data.ipynb:get_nuclear_unavail_rte",
        "window": {"start": str(start), "end": str(end), "hours": len(result)},
        "rules": {
            "deduplication": "exact duplicate on the eight author-selected business columns",
            "event_interval": "floor start and stop to hours; include [start, stop)",
            "dismissed": "excluded",
            "short_unplanned": "under 24 generated hours excluded from nuclear_unavail and included in nuclear_unavail_unplanned",
            "short_other": "events with <=2 generated hours ignored",
            "availability": "annual installed nuclear capacity minus aggregated unavailable capacity",
        },
        "normalization": normalization,
        "version_snapshot": version_audit,
        "aggregation": counters,
        "capacity_csv": {
            "path": str(capacity_csv.relative_to(ROOT)),
            "sha256": sha256(capacity_csv),
        },
        "raw_shards": shards,
        "output": {
            "path": str(output_path.relative_to(ROOT)),
            "rows": len(result),
            "columns": list(result.columns),
            "sha256": sha256(output_path),
            "minimum_nuclear_avail": float(result["nuclear_avail"].min()),
            "maximum_nuclear_avail": float(result["nuclear_avail"].max()),
            "negative_availability_hours": int(result["nuclear_avail"].lt(0).sum()),
        },
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["output"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
