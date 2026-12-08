"""Continue affected nonlinear solves and preserve the original annual archive."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time

import pandas as pd

import run_joint_experiment as joint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    old_manifest = json.loads((args.source/"manifest.json").read_text())
    if old_manifest["status"] != "completed":
        raise ValueError("Original annual run must have completed")
    original = pd.read_csv(args.source/"daily_metrics.csv")
    affected = original[~original.trust_converged]
    months = sorted({(row.market, row.date[:7]) for row in affected.itertuples()})
    shutil.copytree(args.source/"monthly", args.output/"monthly")
    sources = [Path(__file__), Path(joint.__file__), Path(joint.__file__).with_name("joint_optimizer.py"),
               joint.ROOT/"experiments/DEC-06-joint-risk-feedback/protocol.md"]
    manifest = dict(old_manifest, status="running", started_unix=time.time(),
        revision="Numerical iteration continuation and numerical-zero day-count tolerance",
        original_annual_manifest_sha256=joint.dep.sha(args.source/"manifest.json"),
        previous_source_sha256=old_manifest["input_sha256"],
        revision_source_sha256={str(p.relative_to(joint.ROOT)): joint.dep.sha(p) for p in sources},
        continuation_months=months, continuation_jobs=[])
    path = args.output/"manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        with ProcessPoolExecutor(max_workers=3, initializer=joint.initialize) as executor:
            futures = [executor.submit(joint.month_job, (market, month, str(args.output), None))
                       for market, month in months]
            for future in as_completed(futures):
                result = future.result()
                manifest["continuation_jobs"].append(result)
                print(json.dumps(result), flush=True)
        manifest.update(joint.summarize(args.output))
        manifest["status"] = "completed" if not manifest["nonconverged_schedule_rows"] else "completed_with_capped_local_solutions"
    except Exception as exc:
        manifest["status"], manifest["error"] = "failed", repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.time()-manifest["started_unix"]
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("status", "rows", "nonconverged_schedule_rows", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
