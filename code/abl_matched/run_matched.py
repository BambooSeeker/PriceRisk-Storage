"""Version-matched Graph component ablations with independent monthly RNG resets."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/model_02'))
sys.path.insert(0, str(ROOT / 'code/cal_01'))
import run_causal_tailshapformer as graph
from run_graph_calibration import metrics

VARIANTS = {'full': (True, True), 'without_graph': (False, True),
            'without_tail_weighting': (True, False)}


def initialise(seed):
    graph.SEED = seed
    graph.seed_everything()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def monthly_seed(market, month):
    return 20261006 + {'FR': 0, 'ES': 100}[market] + month.month


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    source_files = [Path(__file__), Path(graph.__file__), graph.PANEL,
                    ROOT / 'code/model_01/market_day_samples.py',
                    ROOT / 'code/cal_01/run_graph_calibration.py',
                    ROOT / 'experiments/ABL-MATCHED-20261006/protocol.md']
    manifest = dict(status='running', started_unix=time.time(),
                    experiment='ABL-MATCHED-20261006', variants=VARIANTS,
                    python=platform.python_version(), torch=torch.__version__,
                    device=str(graph.DEVICE), epochs_cap=80, decision_loss=False,
                    monthly_seed_rule='20261006 + (0 FR, 100 ES) + month number',
                    deterministic_algorithms=True,
                    source_sha256={str(p.relative_to(ROOT)): graph.sha256(p)
                                   for p in source_files})
    manifest_path = out / 'run_manifest.json'
    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save()
    rows = []
    try:
        panel = pd.read_parquet(graph.PANEL)
        for market in ['FR', 'ES']:
            samples = graph.collect_rolling_samples(panel, market)
            records = {v: [] for v in VARIANTS}
            for month in pd.date_range('2023-01-01', '2023-12-01', freq='MS'):
                seed = monthly_seed(market, month)
                if market == 'FR' and month.month == 1:
                    initialise(seed)
                    a, _ = graph.fit_month(market, samples, month, 2,
                                          use_decision_loss=False)
                    initialise(seed)
                    b, _ = graph.fit_month(market, samples, month, 2,
                                          use_decision_loss=False)
                    pd.testing.assert_frame_equal(a, b, check_exact=True)
                    manifest['determinism_smoke'] = 'two identical two-epoch fits: exact equality'
                    save()
                reference_keys = None
                for variant, (mask, tail) in VARIANTS.items():
                    started = time.time()
                    initialise(seed)
                    folder = out / market / month.strftime('%Y-%m') / variant
                    frame, summary = graph.fit_month(
                        market, samples, month, 80, use_variable_mask=mask,
                        use_tail_loss=tail, use_calibration=True,
                        use_decision_loss=False,
                        checkpoint_path=folder / 'model_checkpoint.pt')
                    keys = frame[['date', 'hour', 'actual']].reset_index(drop=True)
                    if reference_keys is None:
                        reference_keys = keys
                    else:
                        pd.testing.assert_frame_equal(reference_keys, keys)
                    frame['model'] = variant
                    frame.to_csv(folder / 'predictions.csv', index=False)
                    summary.update(variant=variant, monthly_seed=seed,
                                   use_variable_mask=mask,
                                   elapsed_seconds=time.time() - started)
                    (folder / 'manifest.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
                    records[variant].append(frame)
                    row = dict(market=market, month=month.strftime('%Y-%m'),
                               variant=variant, **metrics(frame))
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
                    print(json.dumps(dict(**row, seconds=summary['elapsed_seconds'])), flush=True)
            for variant, parts in records.items():
                combined = pd.concat(parts, ignore_index=True)
                combined.to_csv(out / f'{market}_{variant}_predictions.csv', index=False)
                rows.append(dict(market=market, month='annual', variant=variant, **metrics(combined)))
            pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
        manifest['status'] = 'completed'
    except Exception as exc:
        manifest.update(status='failed', error=repr(exc))
        raise
    finally:
        manifest['finished_unix'] = time.time()
        save()


if __name__ == '__main__':
    main()
