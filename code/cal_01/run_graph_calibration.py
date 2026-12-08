"""Materialise matched monthly Graph fits and evaluate frozen endpoint rules."""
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

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/model_02'))
import run_causal_tailshapformer as graph
from endpoint_calibration import fit_corrections, apply_corrections


def metrics(frame):
    y,lo,mid,hi=[frame[c].to_numpy(float) for c in ['actual','q10','q50','q90']]
    error=y[:,None]-np.stack([lo,mid,hi],axis=1)
    q=np.array([.1,.5,.9])
    return dict(hours=len(y),mae=float(np.mean(abs(y-mid))),pinball=float(np.maximum(q*error,(q-1)*error).mean()),coverage=float(((y>=lo)&(y<=hi)).mean()),below_q10=float((y<lo).mean()),above_q90=float((y>hi).mean()),width=float((hi-lo).mean()),interval_score80=float((hi-lo+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)).mean()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--end-month',default='2023-12')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new directory; prior results are immutable')
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    graph.seed_everything()
    manifest=dict(status='running',experiment='CAL-01',scope='Graph matched calibration comparison',started_unix=time.time(),device=str(graph.DEVICE),torch=torch.__version__,python=platform.python_version(),seed=graph.SEED,epochs_cap=80,decision_loss=False,calibration_rules=['symmetric reference: original Graph empirical quantile(0.8, method=higher)','directional expansion: separate endpoint violations, each rank ceil((n+1)*0.9)'],selection='one prespecified candidate, no test-month parameter selection',calibration_source='preceding validation month, also used for early stopping',source_sha256={str(p.relative_to(ROOT)):graph.sha256(p) for p in [Path(__file__),Path(graph.__file__),Path(__file__).with_name('endpoint_calibration.py'),graph.PANEL]})
    path=args.output/'run_manifest.json'
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    rows=[]
    frame=pd.read_parquet(graph.PANEL)
    try:
        for market in ['FR','ES']:
            samples=graph.collect_rolling_samples(frame,market)
            market_records={'symmetric':[],'directional':[]}
            for month in pd.date_range('2023-01',args.end_month,freq='MS'):
                started=time.time()
                folder=args.output/market/month.strftime('%Y-%m')
                reference,summary=graph.fit_month(market,samples,month,80,use_variable_mask=True,use_tail_loss=True,use_calibration=True,use_decision_loss=False,checkpoint_path=folder/'model_checkpoint.pt')
                val=pd.read_csv(folder/'validation_predictions_raw.csv')
                raw=pd.read_csv(folder/'test_predictions_raw.csv')
                assert pd.to_datetime(val.date).max()<month<=pd.to_datetime(raw.date).min()
                corrections=fit_corrections(val.actual,val.q10_raw,val.q90_raw)
                # Keep the exact original Graph reference; its empirical rank
                # differs from the finite-sample rank for some month lengths.
                corrections['symmetric']=(summary['validation_radius'],summary['validation_radius'])
                for name,correction in corrections.items():
                    result=raw.copy()
                    result['q10'],result['q50'],result['q90']=apply_corrections(raw.q10_raw,raw.q50,raw.q90_raw,correction)
                    if name=='symmetric':
                        np.testing.assert_allclose(result[['q10','q50','q90']],reference[['q10','q50','q90']],rtol=1e-6,atol=1e-4)
                    result.to_csv(folder/f'test_{name}.csv',index=False)
                    rows.append(dict(market=market,month=month.strftime('%Y-%m'),calibration=name,lower_correction=correction[0],upper_correction=correction[1],**metrics(result)))
                    market_records[name].append(result)
                summary['corrections']=corrections
                summary['elapsed_seconds']=time.time()-started
                (folder/'manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
                pd.DataFrame(rows).to_csv(args.output/'monthly_metrics.csv',index=False)
                print(json.dumps(dict(market=market,month=month.strftime('%Y-%m'),seconds=summary['elapsed_seconds'],metrics=rows[-2:])),flush=True)
            for name,parts in market_records.items():
                combined=pd.concat(parts,ignore_index=True)
                combined.to_csv(args.output/f'{market}_{name}_predictions.csv',index=False)
                rows.append(dict(market=market,month='annual',calibration=name,**metrics(combined)))
        pd.DataFrame(rows).to_csv(args.output/'metrics.csv',index=False)
        manifest['status']='completed'
    except Exception as exc:
        manifest['status']='failed';manifest['error']=repr(exc)
        raise
    finally:
        manifest['finished_unix']=time.time()
        path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
