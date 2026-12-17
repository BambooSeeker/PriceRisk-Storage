"""Recompute article evidence from the versioned research archive."""
from pathlib import Path
import argparse, hashlib, json, sys, time

ROOT=Path(__file__).resolve().parent
for name in ['reproduce','model_01','dec_01','dec_02','dec_03','dec_04','dec_05','mech_05','abl_matched']:
    sys.path.insert(0,str(ROOT/'code'/name))

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def checksums():
    m=json.loads((ROOT/'reference/research_files.json').read_text())
    for row in m:
        p=ROOT/row['path']
        if not p.exists() or sha(p)!=row['sha256']:raise AssertionError('Missing or changed: '+row['path'])
    return {'files_verified':len(m)}

def verify(out):
    import numpy as np
    import pandas as pd
    from table_audit import audit
    result=checksums()
    a=audit(out)
    if a['mismatches']:raise AssertionError(a['mismatches'])
    import csv
    current=json.loads((ROOT/'reference/manuscript_tables.json').read_text(encoding='utf-8'))
    assert set(current)==set(map(str, range(1,23)))
    multi={7,9,11,12,13,18,19}
    for n in range(1,23):
        rows=current[str(n)]
        head=2 if n in multi else 1
        labels=[' '.join(dict.fromkeys(col)) for col in zip(*rows[:head])]
        with (ROOT/f'reference/tables/Table_{n:02}.csv').open(encoding='utf-8',newline='') as f:
            exported=list(csv.reader(f))
        assert exported==[labels,*rows[head:]],n
        if n>=2:
            assert a['tables'][n]==exported,n
        if n>=3:
            assert a['expected'][n]==rows[head:],(n,'Printed table differs from computed values')
    result.update(tail_comparisons=a['tail_comparisons'],tail_intervals_positive=a['tail_intervals_positive'])
    result.update(tables_checked=a['tables_checked'],numeric_cells_checked=a['numeric_cells_checked'])
    source=ROOT/'reference/source-data'
    risk=pd.read_csv(source/'risk_daily_all_models.csv')
    annual=pd.read_csv(source/'risk_response_all_models.csv')
    fields=['market','model','risk_weight'];recomputed=[]
    for keys,g in risk.groupby(fields,sort=True):
        p=g.realized_profit_eur.to_numpy()
        recomputed.append(dict(zip(fields,keys),days=len(g),mean_profit=p.mean(),p5_profit=np.quantile(p,.05),
          negative_days=int((p < -1e-6).sum()),throughput=g.realized_throughput_mwh.mean(),regret=g.regret_eur.mean()))
    rc=pd.DataFrame(recomputed)
    metrics=['days','mean_profit','p5_profit','negative_days','throughput','regret']
    np.testing.assert_allclose(rc.set_index(fields).sort_index()[metrics],annual.set_index(fields).sort_index()[metrics],atol=1e-9,rtol=1e-10)
    rc.to_csv(out/'risk_summary.csv',index=False)
    result.update(realised_daily_rows=len(risk),risk_comparisons=len(rc))
    joint=ROOT/'experiments/DEC-06-joint-risk-feedback/results/annual_numerical_revision_20261023'
    daily=pd.read_csv(joint/'daily_metrics.csv');frozen=pd.read_csv(joint/'annual_summary.csv')
    np.testing.assert_allclose(daily.realised_profit_eur,daily.gross_no_impact_eur-daily.throughput_cost_eur-daily.impact_cost_eur,atol=1e-7,rtol=0)
    fields=['market','arm','risk_weight','policy','settlement']; rows=[]
    for keys,g in daily.groupby(fields):
        rows.append(dict(zip(fields,keys),days=len(g),mean_profit_eur_day=g.realised_profit_eur.mean(),
          p5_profit_eur_day=np.quantile(g.realised_profit_eur,.05),mean_gross_no_impact_eur=g.gross_no_impact_eur.mean(),
          mean_throughput_cost_eur=g.throughput_cost_eur.mean(),mean_impact_cost_eur=g.impact_cost_eur.mean()))
    rc=pd.DataFrame(rows);columns=[c for c in rc if c not in fields]
    np.testing.assert_allclose(rc.set_index(fields).sort_index()[columns],frozen.set_index(fields).sort_index()[columns],rtol=1e-10,atol=1e-7)
    rc.to_csv(out/'joint_summary.csv',index=False)
    paired=pd.read_csv(joint/'paired_changes.csv'); interactions=[]
    for (market,arm,settle),g in daily.groupby(['market','arm','settlement']):
        pv=g.pivot(index='date',columns=['policy','risk_weight'],values='realised_profit_eur')
        for policy in ['linear_pqc','nonlinear_epqc']:
            value=((pv[policy,.5]-pv[policy,0])-(pv['price_taker',.5]-pv['price_taker',0])).mean()
            ref=paired[(paired.market==market)&(paired.arm==arm)&(paired.settlement==settle)&(paired.policy==policy)&(paired.contrast=='mean_risk_feedback_interaction')]
            assert len(ref)==1
            np.testing.assert_allclose(value,ref.iloc[0].mean_change,rtol=1e-10,atol=1e-7)
            interactions.append(dict(market=market,arm=arm,settlement=settle,policy=policy,mean_interaction=value))
    pd.DataFrame(interactions).to_csv(out/'joint_interactions.csv',index=False)
    result.update(joint_daily_rows=len(daily),joint_groups=len(rc),interaction_contrasts=len(interactions),max_physical_residual=float(daily.physical_residual.max()))
    dep=ROOT/'experiments/MECH-05-dependence-selection/results/annual_20261023'
    dd=pd.read_csv(dep/'daily_metrics.csv');ds=pd.read_csv(dep/'annual_summary.csv')
    assert dd.marginal_max_error.abs().max()<1e-9
    fields=['market','model','arm','risk_weight'];rows=[]
    for keys,g in dd.groupby(fields):
        rows.append(dict(zip(fields,keys),energy_score=g.energy_score.mean(),variogram_score=g.variogram_score.mean(),
          projected_profit_crps=g.projected_profit_crps.mean(),
          mean_profit_eur_day=g.realised_profit_eur.mean(),p5_profit_eur_day=np.quantile(g.realised_profit_eur,.05)))
    rc=pd.DataFrame(rows);cols=[c for c in rc if c not in fields]
    np.testing.assert_allclose(rc.set_index(fields).sort_index()[cols],ds.set_index(fields).sort_index()[cols],rtol=1e-10,atol=1e-9)
    rc.to_csv(out/'dependence_summary.csv',index=False)
    result.update(dependence_daily_rows=len(dd),dependence_comparisons=len(rc))
    # Recompute repaired PatchTST scores directly from hourly output, matching the
    # canonical observed-price column used by the original common evaluation.
    patch=ROOT/'experiments/MODEL-01-deep-probabilistic-baseline/results/patchtst_scale_repair_20261023'
    baseline=ROOT/'experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918/tft_quantile_rolling_2023'
    frozen=pd.read_csv(source/'patch_forecast_scores.csv');scores=[]
    for market in ['FR','ES']:
        p=pd.read_csv(patch/f'{market}_predictions_calibrated.csv');c=pd.read_csv(baseline/f'{market}_predictions_calibrated.csv')
        assert np.array_equal(p[['date','hour']].astype(str).values,c[['date','hour']].astype(str).values)
        y=c.actual.to_numpy();lo=p.q10.to_numpy();mid=p.q50.to_numpy();hi=p.q90.to_numpy()
        row=dict(market=market,mae=np.abs(y-mid).mean(),rmse=np.sqrt(((y-mid)**2).mean()),
          pinball=np.mean([np.maximum(q*(y-p[col]),(q-1)*(y-p[col])) for q,col in[(.1,'q10'),(.5,'q50'),(.9,'q90')]]),
          coverage=np.mean((y>=lo)&(y<=hi)),width=np.mean(hi-lo),interval_score80=np.mean(hi-lo+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)))
        r=frozen[(frozen.market==market)&(frozen.variant=='repaired_refit')].iloc[0]
        for col in row:
            if col!='market':np.testing.assert_allclose(row[col],r[col],atol=1e-9,rtol=1e-10)
        scores.append(row)
    pd.DataFrame(scores).to_csv(out/'patch_forecast_scores.csv',index=False)
    # KernelSHAP additivity and paired monthly attribution shares.
    shap=pd.read_csv(ROOT/'experiments/MECH-03-graph-shap-attribution/results/predictive_shap_20260918/kernelshap_feature_groups.csv')
    keys=['market','month','delivery_date','state']
    totals=shap.groupby(keys).agg(value=('shap_eur_mwh','sum'),base=('baseline_eur_mwh','first'),pred=('prediction_eur_mwh','first'))
    np.testing.assert_allclose(totals.value+totals.base,totals.pred,atol=1e-8,rtol=0)
    result['shap_explanations_checked']=len(totals)
    from article_checks import verify_extra
    result.update(verify_extra(out,ds,shap))
    import subprocess
    subprocess.run([sys.executable,'-B',str(ROOT/'code/reproduce/verify_fig1.py'),str(out/'fig1')],check=True,
                   stdout=subprocess.DEVNULL)
    demonstration=json.loads((out/'fig1/traceability.json').read_text(encoding='utf-8'))
    result['fig1_inputs']=len(demonstration['data'])
    result['fig1_scenarios_checked']=sum(d['paths'] for d in demonstration['days'].values())
    assert result['fig1_inputs']==11 and result['fig1_scenarios_checked']==7*365
    return result

def replay(out):
    """Reload all 24 frozen independent-response models, using their input data."""
    import numpy as np
    import pandas as pd
    import joblib
    from threadpoolctl import threadpool_limits
    from evaluate_independent_response import features,prices
    threadpool_limits(2)
    folder=ROOT/'experiments/DEC-05-independent-response/results/rolling_20261006'
    saved=pd.read_csv(folder/'hourly_response.csv');saved['timestamp_utc']=pd.to_datetime(saved.timestamp_utc,utc=True)
    records=[]
    for market in ['FR','ES']:
        _,x,_=features(market)
        for month in range(1,13):
            g=saved[(saved.market==market)&(saved.power_mw==2000)&(saved.policy=='nonlinear_epqc')&saved.delivery_date.str.startswith(f'2023-{month:02}')]
            model=joblib.load(folder/f'models/{market}_2023-{month:02}.joblib')
            _,delta=prices(model,x.loc[pd.DatetimeIndex(g.timestamp_utc)],g.observed_price.to_numpy(),g.net_offer_mw.to_numpy())
            np.testing.assert_allclose(delta,g.response,atol=1e-7,rtol=0)
            records.append(dict(market=market,month=month,hours=len(g),max_abs_difference=float(np.abs(delta-g.response).max())))
    pd.DataFrame(records).to_csv(out/'gbt_model_replay.csv',index=False)
    return dict(models_replayed=len(records),hourly_responses=sum(r['hours'] for r in records),max_abs_difference=max(r['max_abs_difference'] for r in records))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['verify','replay'],default='verify')
    p.add_argument('--output',type=Path,default=ROOT/'reproduced')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    result=verify(a.output) if a.mode=='verify' else replay(a.output)
    result.update(status='passed',mode=a.mode,elapsed_seconds=time.monotonic()-start)
    (a.output/f'{a.mode}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
