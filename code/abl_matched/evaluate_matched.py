"""Audit paired forecasts and evaluate actual-price settlement with the locked engine."""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/model_01'))
import run_common_probability_decision as common
from scoring import hourly_scores, forecast_contrasts, paired_profit

VARIANTS = ['full', 'without_graph', 'without_tail_weighting']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--market', choices=['FR', 'ES'], required=True)
    parser.add_argument('--smoke-days', type=int)
    args = parser.parse_args()
    source = ROOT / 'experiments/ABL-MATCHED-20261006/results/matched_20261006'
    out = source.parent / ('decision_smoke' if args.smoke_days else 'decision_matched') / args.market
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    manifest = dict(status='running', market=args.market, started_unix=started,
                    smoke_days=args.smoke_days, scenarios=common.SCENARIOS,
                    weights=common.LAMBDAS, battery=asdict(common.Battery()),
                    bootstrap=dict(replicates=2000, length=7, seed=20260907,
                                   unit='successive observed delivery days', intervals='pointwise percentile 95%'),
                    code_sha256={str(p.relative_to(ROOT)):common.sha256(p) for p in
                                 [Path(__file__), Path(__file__).with_name('scoring.py'),
                                  Path(common.__file__), ROOT/'code/dec_01/run_dec01.py',
                                  ROOT/'code/dec_03/run_dec03.py']})
    path = out / 'manifest.json'
    def save():
        path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save()
    try:
        frames, sources, audits, annual, forecast_pairs = {}, {}, [], [], []
        timezone = {'FR':'Europe/Paris', 'ES':'Europe/Madrid'}[args.market]
        for variant in VARIANTS:
            file = source / f'{args.market}_{variant}_predictions.csv'
            if args.smoke_days and not file.exists():
                file = source / args.market / '2023-01' / variant / 'predictions.csv'
            sources[str(file)] = common.sha256(file)
            f = pd.read_csv(file, parse_dates=['date']).sort_values(['date','hour']).reset_index(drop=True)
            if args.smoke_days:
                f = f[f.date.isin(sorted(f.date.unique())[:args.smoke_days])].reset_index(drop=True)
            if f.duplicated(['date','hour']).any():
                raise ValueError('Duplicate delivery observation')
            for day, group in f.groupby('date', sort=True):
                bounds = pd.DatetimeIndex([day, day+pd.Timedelta(days=1)]).tz_localize(timezone)
                expected = int((bounds[1]-bounds[0]).total_seconds()/3600)
                if not np.array_equal(group.hour.to_numpy(), np.arange(expected)):
                    raise ValueError(f'Invalid local delivery day: {day}')
            frames[variant] = f
            if variant != 'full':
                pd.testing.assert_frame_equal(frames['full'][['date','hour','actual']],f[['date','hour','actual']])
                forecast_pairs.extend(dict(market=args.market, variant=variant, **r)
                                      for r in forecast_contrasts(frames['full'], f))
            scores = hourly_scores(f)
            annual.append(dict(market=args.market, variant=variant, hours=len(f),
                               days=f.date.nunique(), **scores.drop(columns='date').mean().to_dict()))
            audits.append(dict(variant=variant, first_day=str(f.date.min().date()),
                               last_day=str(f.date.max().date()), hours=len(f), days=f.date.nunique()))
        manifest.update(input_sha256=sources, sample_audit=audits)
        panel = ROOT / 'data/processed/rep_04/core_forecast_decision_panel.parquet'
        assert common.sha256(panel) == common.PANEL_SHA256
        manifest['panel_sha256'] = common.PANEL_SHA256
        save()
        pd.DataFrame(annual).to_csv(out/'forecast_annual.csv',index=False)
        pd.DataFrame(forecast_pairs).to_csv(out/'forecast_paired_changes.csv',index=False)
        common.OUT = out
        correlations = {h:common.complete_history_correlation(panel,args.market,h) for h in common.DELIVERY_HORIZONS}
        solve, calls = common.optimize_cvar, 0
        def progress(*a, **kw):
            nonlocal calls
            result = solve(*a, **kw)
            calls += 1
            if calls % 120 == 0:
                print(json.dumps(dict(market=args.market, solves=calls, seconds=time.time()-started)), flush=True)
            return result
        common.optimize_cvar = progress
        summary = common.run_market(args.market, frames, correlations, common.Battery())
        (out/'decision_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        daily = pd.read_csv(out/f'{args.market}_daily_metrics.csv')
        if not np.isfinite(daily.realized_profit_eur).all():
            raise ValueError('Non-finite settlement profit')
        if daily.realized_constraint_residual.max() > 1e-5:
            raise ValueError('Physical feasibility tolerance exceeded')
        rows = []
        for weight in common.LAMBDAS:
            table = daily[daily.risk_weight.eq(weight)].pivot(index='date',columns='model',values='realized_profit_eur').sort_index()
            for variant in VARIANTS[1:]:
                rows.append(dict(market=args.market,variant=variant,risk_weight=weight,
                                 days=len(table),**paired_profit(table['full'],table[variant])))
        pd.DataFrame(rows).to_csv(out/'decision_paired_changes.csv',index=False)
        manifest.update(status='completed', daily_records=len(daily),
                        max_constraint_residual=float(daily.realized_constraint_residual.max()))
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
    except Exception as exc:
        manifest.update(status='failed',error=repr(exc))
        raise
    finally:
        manifest['elapsed_seconds']=time.time()-started
        save()


if __name__ == '__main__':
    main()
