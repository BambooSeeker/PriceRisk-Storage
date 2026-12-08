"""Verify a completed CAL-01 run and compare with immutable v15 forecasts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/CAL-01-directional-calibration/results/graph_matched_20261006'
OLD=ROOT/'experiments/MODEL-02-causal-tailshapformer/results/rolling_2023_correction_20260918'
manifest=json.loads((OUT/'run_manifest.json').read_text())
assert manifest['status']=='completed',manifest['status']
rows=[]
for market in ['FR','ES']:
    for month in pd.date_range('2023-01','2023-12',freq='MS').strftime('%Y-%m'):
        old=pd.read_csv(OLD/market/month/'test_predictions_calibrated.csv').sort_values(['date','hour'])
        new=pd.read_csv(OUT/market/month/'test_symmetric.csv').sort_values(['date','hour'])
        candidate=pd.read_csv(OUT/market/month/'test_directional.csv').sort_values(['date','hour'])
        pd.testing.assert_frame_equal(old[['date','hour']].reset_index(drop=True),new[['date','hour']].reset_index(drop=True))
        assert np.max(abs(old.actual.to_numpy()-new.actual.to_numpy()))<.001
        np.testing.assert_array_equal(new.q50.to_numpy(),candidate.q50.to_numpy())
        diff=abs(old[['q10','q50','q90']].to_numpy()-new[['q10','q50','q90']].to_numpy())
        rows.append(dict(market=market,month=month,hours=len(new),max_quantile_difference=float(diff.max()),mean_quantile_difference=float(diff.mean()),q50_unchanged_between_calibrations=True))
audit=pd.DataFrame(rows)
audit.to_csv(OUT/'reconstruction_comparison.csv',index=False)
metrics=pd.read_csv(OUT/'metrics.csv')
annual=metrics[metrics.month.eq('annual')].copy()
annual.to_csv(OUT/'annual_forecast_comparison.csv',index=False)
summary=dict(reconstruction_months=len(audit),max_difference_from_v15=float(audit.max_quantile_difference.max()),within_1e4_tolerance=bool((audit.max_quantile_difference<=1e-4).all()),median_fixed_within_calibration_pairs=True,decision_evaluation_completed=False,manuscript_updated=False,outputs_sha256={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*.csv')})
summary['matching_months_at_1e4_tolerance']=int((audit.max_quantile_difference<=1e-4).sum())
decision=OUT.parent/'graph_decision_matched_20261006'
if all((decision/m/'paired_calibration_changes.csv').exists() for m in ['FR','ES']):
    pairs=[]
    for market in ['FR','ES']:
        status=json.loads((decision/market/'manifest.json').read_text())
        assert status['status']=='completed'
        daily=pd.read_csv(decision/market/f'{market}_daily_metrics.csv')
        assert len(daily)=={'FR':349,'ES':365}[market]*8
        assert daily.realized_constraint_residual.max()<1e-7
        assert daily.scenario_count.eq(365).all()
        pairs.append(pd.read_csv(decision/market/'paired_calibration_changes.csv'))
    pd.concat(pairs).to_csv(decision/'paired_calibration_changes.csv',index=False)
    summary['decision_evaluation_completed']=True
    summary['decision_rows']=int(sum(len(pd.read_csv(decision/m/f'{m}_daily_metrics.csv')) for m in ['FR','ES']))
    summary['decision_scope']='Graph only; same monthly fits; two calibrations; four CVaR weights'
    summary['promotion']='Retain v15; candidate has market- and weight-dependent effects'
(OUT/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(annual.to_string(index=False))
print(json.dumps({k:v for k,v in summary.items() if k!='outputs_sha256'},indent=2))
