"""Verify complete matched outputs and collect compact, reproducible result tables."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/ABL-MATCHED-20261006/results'
FIT=OUT/'matched_20261006'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run=json.loads((FIT/'run_manifest.json').read_text())
    assert run['status']=='completed'
    replay=json.loads((FIT/'checkpoint_replay.json').read_text())
    assert replay['status']=='passed' and replay['checkpoints']==72
    checks=[]
    for market in ['FR','ES']:
        for month in range(1,13):
            for variant in ['full','without_graph','without_tail_weighting']:
                folder=FIT/market/f'2023-{month:02d}'/variant
                m=json.loads((folder/'manifest.json').read_text())
                checkpoint=folder/'model_checkpoint.pt'
                assert sha(checkpoint)==m['checkpoint_sha256']
                assert m['monthly_seed']==20261006+(0 if market=='FR' else 100)+month
                assert m['use_decision_loss'] is False
                assert m['use_calibration'] is True
                assert m['use_variable_mask']==(variant!='without_graph')
                assert m['use_tail_loss']==(variant!='without_tail_weighting')
                val=pd.read_csv(folder/'validation_predictions_raw.csv',parse_dates=['date'])
                test=pd.read_csv(folder/'predictions.csv',parse_dates=['date'])
                assert val.date.max()<pd.Timestamp(f'2023-{month:02d}-01')<=test.date.min()
                checks.append(dict(market=market,month=month,variant=variant,
                                   checkpoint_bytes=checkpoint.stat().st_size,checkpoint_sha256=sha(checkpoint)))
    forecast,fp,dp,decision=[],[],[],[]
    sources={}
    total=0
    for market in ['FR','ES']:
        folder=OUT/'decision_matched'/market
        m=json.loads((folder/'manifest.json').read_text())
        assert m['status']=='completed' and m['smoke_days'] is None
        forecast.append(pd.read_csv(folder/'forecast_annual.csv'))
        fp.append(pd.read_csv(folder/'forecast_paired_changes.csv'))
        dp.append(pd.read_csv(folder/'decision_paired_changes.csv'))
        daily=pd.read_csv(folder/f'{market}_daily_metrics.csv')
        assert len(daily)==daily.date.nunique()*3*4
        total+=len(daily)
        for (variant,weight),g in daily.groupby(['model','risk_weight']):
            decision.append(dict(market=market,variant=variant,risk_weight=weight,
                                 days=len(g),mean_profit=g.realized_profit_eur.mean(),
                                 p5_profit=g.realized_profit_eur.quantile(.05),
                                 negative_profit_days=int((g.realized_profit_eur<0).sum()),
                                 negative_profit_frequency=float((g.realized_profit_eur<0).mean()),
                                 mean_throughput_mwh=g.realized_throughput_mwh.mean(),
                                 mean_regret_eur=g.regret_eur.mean(),
                                 max_constraint_residual=g.realized_constraint_residual.max()))
        for file in folder.glob('*.csv'):
            sources[str(file.relative_to(ROOT))]=sha(file)
    annual=pd.concat(forecast,ignore_index=True)
    fit_scores=pd.read_csv(FIT/'metrics.csv').query("month == 'annual'")
    for r in annual.itertuples():
        original=fit_scores[(fit_scores.market==r.market)&(fit_scores.variant==r.variant)].iloc[0]
        for name in ['mae','pinball','coverage','below_q10','above_q90','width','interval_score80']:
            np.testing.assert_allclose(getattr(r,name),original[name],rtol=1e-10,atol=1e-10)
    annual.to_csv(OUT/'forecast_annual.csv',index=False)
    pd.concat(fp,ignore_index=True).to_csv(OUT/'forecast_paired_changes.csv',index=False)
    pd.concat(dp,ignore_index=True).to_csv(OUT/'decision_paired_changes.csv',index=False)
    pd.DataFrame(decision).to_csv(OUT/'decision_annual.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'checkpoint_inventory.csv',index=False)
    audit=dict(status='verified',monthly_fits=len(checks),daily_decisions=total,
               checkpoint_bytes=sum(x['checkpoint_bytes'] for x in checks),
               forecast_scores_independently_recomputed=True,
               checkpoint_replay_verified=True,
               checkpoint_replay_max_abs_difference=replay['max_abs_difference'],
               checkpoint_hashes_verified=True,validation_precedes_test=True,
               source_sha256=sources,training_manifest_sha256=sha(FIT/'run_manifest.json'))
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(annual.to_string(index=False))
    print(pd.DataFrame(decision).to_string(index=False))
    print(json.dumps(audit|{'source_sha256':'see verification.json'},indent=2))


if __name__=='__main__': main()
