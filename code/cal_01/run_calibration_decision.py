"""Paired calibration comparison through the unchanged common decision engine."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/model_01'))
import run_common_probability_decision as common


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--market',choices=['FR','ES'],required=True)
    parser.add_argument('--smoke-days',type=int)
    args=parser.parse_args()
    source=ROOT/'experiments/CAL-01-directional-calibration/results/graph_matched_20261006'
    name='graph_decision_smoke_20261006' if args.smoke_days else 'graph_decision_matched_20261006'
    out=source.parent/name/args.market
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    started=time.time()
    frames={}
    for variant in ['symmetric','directional']:
        f=pd.read_csv(source/f'{args.market}_{variant}_predictions.csv')
        f['date']=pd.to_datetime(f.date)
        if args.smoke_days:
            f=f[f.date.isin(sorted(f.date.unique())[:args.smoke_days])]
        frames[variant]=f.sort_values(['date','hour']).reset_index(drop=True)
    pd.testing.assert_frame_equal(frames['symmetric'][['date','hour','actual','q50']],frames['directional'][['date','hour','actual','q50']])
    if not args.smoke_days:
        assert frames['symmetric'].date.nunique()=={'FR':349,'ES':365}[args.market]
    panel=ROOT/'data/processed/rep_04/core_forecast_decision_panel.parquet'
    assert common.sha256(panel)==common.PANEL_SHA256
    manifest=dict(status='running',market=args.market,smoke_days=args.smoke_days,started_unix=started,scope='same Graph forecast, two calibration rules, four common risk weights',seed=common.SEED,scenarios=common.SCENARIOS,weights=common.LAMBDAS,source_sha256={str(source/f'{args.market}_{v}_predictions.csv'):common.sha256(source/f'{args.market}_{v}_predictions.csv') for v in ['symmetric','directional']},engine_sha256=common.sha256(Path(common.__file__)))
    path=out/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    common.OUT=out
    correlations={h:common.complete_history_correlation(panel,args.market,h) for h in common.DELIVERY_HORIZONS}
    solve=common.optimize_cvar
    calls=0
    def progress(*a,**kw):
        nonlocal calls
        result=solve(*a,**kw)
        calls+=1
        if calls%80==0:
            print(json.dumps(dict(market=args.market,completed_solver_calls=calls,elapsed_seconds=time.time()-started)),flush=True)
        return result
    common.optimize_cvar=progress
    try:
        summary=common.run_market(args.market,frames,correlations,common.Battery())
        (out/'decision_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        daily=pd.read_csv(out/f'{args.market}_daily_metrics.csv')
        n=daily.date.nunique()
        rng=np.random.default_rng(common.BOOTSTRAP_SEED)
        starts=rng.integers(0,n,size=(2000,int(np.ceil(n/7))))
        idx=((starts[:,:,None]+np.arange(7))%n).reshape(2000,-1)[:,:n]
        rows=[]
        for w in common.LAMBDAS:
            sub=daily[daily.risk_weight.eq(w)].pivot(index='date',columns='model',values='realized_profit_eur').sort_index()
            a,b=sub.symmetric.to_numpy(),sub.directional.to_numpy()
            dm=(b[idx]-a[idx]).mean(axis=1)
            dp=np.quantile(b[idx],.05,axis=1)-np.quantile(a[idx],.05,axis=1)
            rows.append(dict(market=args.market,risk_weight=w,days=n,reference_mean=a.mean(),candidate_mean=b.mean(),mean_change=(b-a).mean(),mean_ci_low=np.quantile(dm,.025),mean_ci_high=np.quantile(dm,.975),reference_p5=np.quantile(a,.05),candidate_p5=np.quantile(b,.05),p5_change=np.quantile(b,.05)-np.quantile(a,.05),p5_ci_low=np.quantile(dp,.025),p5_ci_high=np.quantile(dp,.975)))
        pd.DataFrame(rows).to_csv(out/'paired_calibration_changes.csv',index=False)
        manifest['status']='completed'
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
    except Exception as exc:
        manifest['status']='failed';manifest['error']=repr(exc)
        raise
    finally:
        manifest['elapsed_seconds']=time.time()-started
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
