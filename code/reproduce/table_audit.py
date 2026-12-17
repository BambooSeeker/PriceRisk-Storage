"""Read-only reconciliation of every numeric Case Study table with frozen outputs."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'reference/source-data'
OLD=DATA/'accepted_v17'
FILES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    p=Path(p);FILES[str(p)]=sha(p);return pd.read_csv(p)
def one(df,**keys):
    mask=np.ones(len(df),bool)
    for k,v in keys.items():mask&=df[k].eq(v).to_numpy()
    z=df.loc[mask];assert len(z)==1,(keys,len(z));return z.iloc[0]
def f(v,n=2):return f'{v:.{n}f}'
def ci(r,prefix='mean'):return f'[{r[prefix+"_ci_low"]:.2f}, {r[prefix+"_ci_high"]:.2f}]'

MODELS={'TFT':'TFT-quantile','PatchTST':'PatchTST-quantile','iTransformer':'iTransformer-quantile',
        'Chronos-2 LoRA':'Chronos-2 LoRA','Graph-TailSHAPformer':'Graph-TailSHAPformer'}
VAR={'Full graph forecaster':'full','Unrestricted variable attention':'without_graph',
     'Unrestricted attention':'without_graph','Unweighted pinball':'without_tail_weighting'}
POL={'Price taking':'price_taker','Linear PQC':'linear_pqc','Nonlinear EPQC':'nonlinear_epqc'}
ARM={'Independent':'independent','Historical':'legacy','Residual':'residual',
     'Energy-score selection':'energy_selected','Profit CRPS selection':'profit_selected'}
DMODEL={'Chronos-2 LoRA':'Chronos-2-LoRA','TFT':'TFT-inspired','Graph-TailSHAPformer':'Graph-matched-full'}

POL.update({'Linear':'linear_pqc','Nonlinear':'nonlinear_epqc'})
ARM.update({'Historical prices':'legacy','Forecast errors':'residual',
            'Energy score selection':'energy_selected','Profit CRPS':'profit_selected'})

def audit(outdir=None):
    from settled_tail import recompute
    tail_results=recompute(outdir)
    tables={int(k):v for k,v in json.loads((ROOT/'reference/table_reference.json').read_text(encoding='utf-8')).items()}
    risk=read(DATA/'risk_response_all_models.csv');changes=read(DATA/'risk_response_paired_changes.csv')
    fore=read(OLD/'matched_forecast_annual.csv');fore_ci=read(OLD/'matched_forecast_paired_changes.csv')
    mat=read(OLD/'matched_decision_annual.csv');mat_ci=read(OLD/'matched_decision_paired_changes.csv')
    dep=read(DATA/'dependence_annual_summary.csv');joint=read(DATA/'joint_annual_summary.csv');joint_ci=read(DATA/'joint_paired_changes.csv')
    cap=read(OLD/'capacity_response_summary.csv');ind=read(OLD/'independent_annual_summary.csv')
    ind_ci=read(OLD/'independent_paired_policy_changes.csv');fits=read(OLD/'independent_monthly_fit.csv')
    support=read(ROOT/'experiments/DEC-04-spqc-price-maker-bidding/results/local_day_revision_20261006/curve_support_audit.csv')
    norm=read(DATA/'audit_normalised_attribution_summary.csv')
    mech=ROOT/'experiments/MECH-03-graph-shap-attribution/results'
    amp=read(mech/'integrated_20260918/predictive_tail_amplification.csv')
    flow=read(mech/'integrated_20260918/price_node_mechanism_summary.csv')
    nodes={m:read(mech/f'schreyer_subgraph_20260918/{m}_node_mechanism_metrics.csv') for m in ['FR','ES']}
    score={};patch=read(DATA/'patch_forecast_scores.csv')
    baseline=ROOT/'experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918'
    dirs={'TFT':'tft_quantile_rolling_2023','iTransformer':'itransformer_quantile_rolling_2023','Chronos-2 LoRA':'chronos2_lora_rolling_2023'}
    for m in ['FR','ES']:
        for model in MODELS:
            if model=='PatchTST':score[m,model]=one(patch,market=m,variant='repaired_refit');continue
            p=baseline/dirs[model]/f'{m}_predictions_calibrated.csv' if model in dirs else ROOT/f'experiments/MODEL-02-causal-tailshapformer/results/rolling_2023_correction_20260918/{m}_predictions_calibrated.csv'
            d=read(p);y=d.actual.to_numpy();lo=d.q10.to_numpy();mid=d.q50.to_numpy();hi=d.q90.to_numpy()
            score[m,model]=dict(mae=np.abs(y-mid).mean(),rmse=np.sqrt(np.mean((y-mid)**2)),
                pinball=np.mean([np.maximum(q*(y-d[col]),(q-1)*(y-d[col])) for q,col in [(.1,'q10'),(.5,'q50'),(.9,'q90')]]),
                coverage=np.mean((y>=lo)&(y<=hi)),width=np.mean(hi-lo),
                interval_score80=np.mean(hi-lo+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)),
                below_q10=np.mean(y<lo),above_q90=np.mean(y>hi))
    expected={};checks=[]
    for n,rows in tables.items():
        if n==2:continue
        out=[]
        for ix,row in enumerate(rows[1:],1):
            m=row[0];e=list(row)
            if n in [3,4]:
                s=score[m,row[1]]
                if n==3:e[2:]=[f(100*s[k],1) if k=='coverage' else f(s[k],1 if k=='width' else 2) for k in ['mae','rmse','pinball','coverage','width','interval_score80']]
                else:e[2:]=[f(100*s[k],1) for k in ['below_q10','above_q90']]
            elif n in [5,6,7]:
                w=float(row[2]) if n!=5 else 0.;model=MODELS[row[1]]
                r=one(changes if n==7 else risk,market=m,model=model,risk_weight=w)
                if n==5:e[2:]=[f(r.mean_profit),f(r.p5_profit),f(r.regret),str(int(r.negative_days))]
                elif n==6:e[3:]=[f(r.mean_profit),f(r.p5_profit),str(int(r.negative_days)),f(r.throughput)]
                else:e[3:]=[f(r.mean_change),ci(r),f(r.p5_change),ci(r,'p5')]
            elif n in [8,9,10,11]:
                v=VAR[row[1]]
                if n==8:
                    r=one(fore,market=m,variant=v);e[2:]=[f(r[k]) for k in ['mae','pinball','interval_score80']]
                elif n==9:
                    e=e[:2]
                    for metric in ['mae','pinball','interval_score80']:
                        r=one(fore_ci,market=m,variant=v,metric=metric);e.extend([f(r.change,3),f'[{r.ci_low:.2f}, {r.ci_high:.2f}]'])
                else:
                    r=one(mat if n==10 else mat_ci,market=m,variant=v,risk_weight=float(row[2]))
                    e[3:]=[f(r.mean_profit),f(r.p5_profit),str(int(r.negative_profit_days)),f(r.mean_throughput_mwh)] if n==10 else [f(r.mean_change),ci(r),f(r.p5_change),ci(r,'p5')]
            elif n==12:
                r=one(dep,market=m,model=DMODEL[row[1]],arm=ARM[row[2]],risk_weight=.5)
                e[3:]=[f(r.energy_score,3),f(r.variogram_score,3),f(r.projected_profit_crps,3),f(r.mean_profit_eur_day),f(r.p5_profit_eur_day)]
            elif n in [13,14]:
                r=one(cap,market=m,power_mw=float(row[1])*1000)
                if n==13:
                    j=one(ind_ci,market=m,power_mw=float(row[1])*1000,policy='nonlinear_epqc')
                    e[2:]=[f(r.profit_gain_eur_day/1000),f(r.profit_gain_pct),f(j.profit_gain_eur_day/1000),f(j.profit_gain_pct),f'[{j.gain_ci_low/1000:.2f}, {j.gain_ci_high/1000:.2f}]']
                else:e[2:]=[f'[{r.profit_gain_ci_low_eur_day/1000:.2f}, {r.profit_gain_ci_high_eur_day/1000:.2f}]',f(r.price_taker_p5_eur_day/1000),f(r.epqc_p5_eur_day/1000),f(100*r.positive_gain_day_share,1)]
            elif n==15:
                r=one(ind,market=m,power_mw=float(row[1])*1000,policy=POL[row[2]])
                e[3:]=[f(r.mean_profit/1000),f(r.p5_profit/1000),str(int(r.negative_days)),f(100*r.shifted_outside_share)]
            elif n==16:
                r=one(fits,market=m,month=int(row[1]));e[2:]=[str(int(r.leaves)),str(int(r.refit_rows)),f(r.validation_mae),f(r.test_mae)]
            elif n==17:
                r=one(support,market=m,power_mw=float(row[1])*1000,policy='nonlinear_epqc')
                e[2:]=[f(100*r[k]) for k in ['baseline_outside_share','shifted_outside_share','active_shifted_outside_share']]
            elif n==18:
                keys=dict(market=m,arm=ARM[row[1]],settlement={'EPQC':'primary','GBT':'independent_gbt'}[row[2]],risk_weight=.5)
                taker=one(joint_ci,**keys,contrast='risk_effect',policy='price_taker')
                feed=one(joint_ci,**keys,contrast='risk_effect',policy=POL[row[3]])
                inter=one(joint_ci,**keys,contrast='mean_risk_feedback_interaction',policy=POL[row[3]])
                e[4:]=[f(taker.mean_change/1000),f(feed.mean_change/1000),f(inter.mean_change/1000),f'[{inter.mean_ci_low/1000:.2f}, {inter.mean_ci_high/1000:.2f}]']
                r=one(tail_results,market=m,arm=keys['arm'],settlement=keys['settlement'],policy=POL[row[3]])
                e.extend([f(r.tail_change/1000),f'[{r.tail_low/1000:.2f}, {r.tail_high/1000:.2f}]'])
            elif n==19:
                keys=dict(market=m,arm='legacy',settlement='independent_gbt',policy=POL[row[1]])
                a=one(joint,**keys,risk_weight=0);b=one(joint,**keys,risk_weight=.5)
                e[2:]=[f(v/1000) for v in [a.mean_profit_eur_day,b.mean_profit_eur_day,b.mean_gross_no_impact_eur-a.mean_gross_no_impact_eur,
                    a.mean_throughput_cost_eur-b.mean_throughput_cost_eur,a.mean_impact_cost_eur-b.mean_impact_cost_eur,b.mean_profit_eur_day-a.mean_profit_eur_day]]
            elif n==20:
                r=one(nodes[m],node='price_da_'+m);e[2:]=[f(r.linear_r2 if row[1]=='Linear SCM' else r.gbt_r2,3),f'{r.test_rows:,}']
            elif n==21:
                key={'Carbon price':'carbon_price_','Nuclear availability':'nuclear_avail_rte_','Load forecast':'load_da_','Reservoir filling':'filling_rate_',
                     'Gas price':'gas_price_','Solar forecast':'solar_da_','Wind forecast':'wind_da_'}[row[1]]+m
                r=one(flow,market=m,parent=key);e[2]=f(r.mean_absolute_flow,1)
            elif n==22:
                r=one(amp,market=m,feature_group=row[1].replace(' ','_'));j=one(norm,market=m,feature_group=row[1].replace(' ','_'))
                e[2:]=[f(r.typical),f(r['tail']),f(r.tail_to_typical_ratio),f(j.mean_difference_pp),f'[{j.selected_month_pair_ci_low:.2f}, {j.selected_month_pair_ci_high:.2f}]']
            assert len(row)==len(e),(n,ix,len(row),len(e))
            for col,(a,b) in enumerate(zip(row,e)):
                if a!=b:checks.append(dict(table=n,row=ix,column=col,manuscript=a,source=b))
            out.append(e)
        expected[n]=out
    return dict(tables=tables,expected=expected,mismatches=checks,files=FILES,
                tables_checked=len(expected),numeric_cells_checked=sum(
                    sum(any(c.isdigit() for c in value) for value in row[2:])
                    for rows in expected.values() for row in rows),
                tail_comparisons=len(tail_results),tail_intervals_positive=int((tail_results.tail_low>0).sum()))

if __name__=='__main__':
    a=audit();print(json.dumps({k:v for k,v in a.items() if k not in ['tables','expected','files']},ensure_ascii=False,indent=2))
