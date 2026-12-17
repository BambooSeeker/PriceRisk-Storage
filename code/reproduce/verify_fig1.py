"""Read the five-model release and frozen attribution records. Rebuild only the example week.
No training, scheduling, fitting, imputation or seasonal resampling occurs in this script."""
from pathlib import Path
import numpy as np
import pandas as pd
import json, hashlib, sys
RELEASE=Path(__file__).resolve().parents[2]
BASE=RELEASE/'figures/source/Fig_01'
FIGARCH=BASE/'regional_inputs'
WORK=Path(sys.argv[1]) if len(sys.argv)>1 else RELEASE/'reproduced/fig1'
DATA=WORK/'source_data'
DATA.mkdir(parents=True,exist_ok=True)
sys.dont_write_bytecode=True
sys.path.insert(0,str(RELEASE/'code/mech_05'))
from dependence import marginal_samples, rearrange, delivery_correlation, expected_shortfall_loss
E=RELEASE/'experiments'
M1=E/'MODEL-01-deep-probabilistic-baseline/results'
fc=M1/'modern_probability/calibrated_correction_20260918'
inputs={'TFT':fc/'tft_quantile_rolling_2023','PatchTST':M1/'patchtst_scale_repair_20261023',
 'iTransformer':fc/'itransformer_quantile_rolling_2023','Chronos-2 LoRA':fc/'chronos2_lora_rolling_2023',
 'Graph-TailSHAPformer':E/'MODEL-02-causal-tailshapformer/results/rolling_2023_correction_20260918'}
D=E/'MECH-05-dependence-selection/results/annual_20261023'
J=E/'DEC-06-joint-risk-feedback/results/annual_numerical_revision_20261023'
A=E/'MECH-03-graph-shap-attribution/results/predictive_shap_20260918'
DAYS=pd.date_range('2023-06-19',periods=7,freq='D')
idx=pd.date_range('2023-06-19',periods=168,freq='h',tz='Europe/Paris').tz_convert('UTC')
audit={'sources':{},'data':{},'totals':{},'checks':{},'days':{}}
def read(fn):
 f=Path(fn)
 x=pd.read_csv(f) if f.suffix=='.csv' else pd.read_parquet(f)
 ref=f.relative_to(RELEASE).as_posix() if f.is_relative_to(RELEASE) else 'illustration/'+f.name
 audit['sources'][ref]={'records':len(x),'digest':hashlib.sha256(f.read_bytes()).hexdigest()}
 return x
def save(d,name,description):
 if d.shape[0]<1 or d.isna().any().any():raise ValueError(name)
 if not np.isfinite(d.select_dtypes('number').to_numpy()).all():raise ValueError(name)
 d.to_csv(DATA/(name+'.csv'),index=False,encoding='utf-8-sig')
 audit['data'][name]={'rows':len(d),'columns':d.columns.tolist(),'purpose':description}
def valid(a,b,name,tol=1e-5):
 a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
 np.testing.assert_allclose(a,b,atol=tol,rtol=0.,err_msg=name)
 audit['checks'][name]=float(np.max(np.abs(a-b)))
def ts(d):
 d=d.copy()
 d['timestamp_utc']=pd.to_datetime(d.timestamp_utc,utc=True).astype('datetime64[ns, UTC]')
 d=d.set_index('timestamp_utc').sort_index()
 assert not d.index.duplicated().any()
 return d
def hourly_week(d):
 w=d.loc[idx].copy().rename_axis("timestamp_utc")
 assert w.index.equals(idx)
 w.insert(0,'delivery_time',w.index.tz_convert('Europe/Paris'))
 return w
def selected(d):
 return d[(d.market=='FR')&(d.policy=='nonlinear_epqc')&(d.arm=='profit_selected')&(d.risk_weight==.5)]
P=ts(read(RELEASE/'data/processed/rep_04/core_forecast_decision_panel.parquet'))
W=hourly_week(P)
W['wind_solar_da_FR']=W.wind_da_FR+W.solar_da_FR
valid(W.residual_load_forecast_FR,W.load_da_FR-W.wind_solar_da_FR,'FR_residual_forecast_MW',1e-7)
save(W[['delivery_time','price_da_FR','price_da_ES','load_da_FR','wind_da_FR','solar_da_FR','wind_solar_da_FR','net_export_FR','residual_load_forecast_FR']].reset_index(),'market','19–25 June, local delivery dates. Price in EUR/MWh and system series in MW. Plotted system data converted to GW.')
week={};full={}
for model,folder in inputs.items():
 g=ts(read(folder/'FR_predictions_calibrated.csv'))
 g=g[['date','hour','actual','q10','q50','q90']]
 assert (g.q10<=g.q50).all() and (g.q50<=g.q90).all()
 assert list(g.index.tz_convert('Europe/Paris').strftime('%Y-%m-%d'))==g.date.tolist()
 valid(g.actual,P.loc[g.index].price_da_FR,model+' reviewed prices (full year)',1.e-4)
 if full:assert g.index.equals(next(iter(full.values())).index)
 full[model]=g
 week[model]=hourly_week(g).assign(model=model).reset_index()
save(pd.concat(week.values()),'forecasts','FR, every model, 168 aligned delivery hours. Calibrated lower and upper quantiles and median, EUR/MWh. Same axes for all forecasters.')
graph=full['Graph-TailSHAPformer']
save(graph[['q50','actual']].reset_index(),'annual_forecast','Annual FR main-comparison forecast, every matched hour, no downsampling. Distinct from attribution checkpoints.')
valid((graph.actual-graph.q50).abs().mean(),17.93,'published Graph MAE, EUR/MWh',.00501)
daily=selected(read(J/'daily_metrics.csv'))
daily=daily[daily.settlement=='primary'].sort_values('date').set_index('date')
hrs=ts(selected(pd.concat([read(p) for p in sorted((J/'monthly').glob('FR_2023-*_hourly.csv'))],ignore_index=True)))
assert hrs.index.equals(graph.index)
assert len(daily)==349 and len(hrs)==8375 and daily.index.is_unique
assert (daily.index==hrs.date.unique()).all()
assert (daily.power_mw==2000).all()
valid(hrs.observed_price_eur_mwh,P.loc[hrs.index].price_da_FR,'settlement price anchor',1e-6)
valid(hrs.net_offer_mw,hrs.discharge_mw-hrs.charge_mw,'net injection MW',1e-7)
assert np.min(hrs.net_offer_mw*0 - hrs.net_offer_mw*hrs.primary_delta)>-1e-4
soc_inc=hrs.charge_mw*.95-hrs.discharge_mw/.95
soc=soc_inc.groupby(hrs.date).cumsum()
valid(hrs.soc_mwh,soc,'storage balance MWh',1e-6)
valid(hrs.groupby('date').soc_mwh.last(),0,'terminal energy MWh',1e-6)
assert hrs.soc_mwh.between(-1e-6,2000+1e-6).all() and hrs.net_offer_mw.abs().max()<=2000+1e-6
assert np.max(np.minimum(hrs.charge_mw.to_numpy(),hrs.discharge_mw.to_numpy()))<1e-5
gross=(hrs.net_offer_mw*hrs.observed_price_eur_mwh).groupby(hrs.date).sum()
impact=(-hrs.net_offer_mw*hrs.primary_delta).groupby(hrs.date).sum()
thru=((hrs.charge_mw+hrs.discharge_mw)*5).groupby(hrs.date).sum()
valid(gross,daily.gross_no_impact_eur,'gross revenue, EUR',.0001)
valid(impact,daily.impact_cost_eur,'impact cost, EUR',.0001)
valid(thru,daily.throughput_cost_eur,'throughput cost, EUR',.0001)
valid(gross-impact-thru,daily.realised_profit_eur,'profit after costs, EUR',.0001)
valid(daily.realised_profit_eur.mean(),108003.36168149566,'annual portfolio mean EUR',1.e-6)
save(hrs[['date','period','net_offer_mw','primary_delta']].reset_index(),'annual_feedback','FR, net injection (MW) and primary estimated price increment (EUR/MWh) at settlement. All evaluated hours in 2023.')
op=hourly_week(hrs)[['delivery_time','date','period','charge_mw','discharge_mw','soc_mwh','net_offer_mw','observed_price_eur_mwh','primary_delta']].reset_index()
save(op,'operation','FR nonlinear EPQC schedule, 2 GW and 2 GWh, weight 0.5, dependence selected using profit CRPS. Dates 21–22 June show energy and dispatch within the same 19–25 June window.')
save(daily[['gross_no_impact_eur','throughput_cost_eur','impact_cost_eur','realised_profit_eur']].reset_index(),'settlement','FR 2023, primary response. Signed cumulative settlement uses all seven example days. Histogram uses all evaluated days.')
# Verify each illustrative portfolio scenario matrix against the archived arrays for the same source, date and dependence arm.
audit0=read(D/'monthly/FR_Chronos-2-LoRA_2023-06_audit.csv')
sel=read(D/'monthly/FR_Chronos-2-LoRA_2023-06_selection.csv')
alpha=sel.sort_values(['profit_crps','alpha']).iloc[0].alpha
assert alpha==0.0
scenario_summary=[]
for day in DAYS:
 date=day.strftime('%Y-%m-%d')
 af=audit0[(audit0.arm=='profit_selected')&(audit0.date==date)].iloc[0]
 assert af.profit_selected_alpha==alpha and af.periods==24
 q=week['Chronos-2 LoRA'].set_index('timestamp_utc')
 q=q[q.date==date]
 s=int(af.scenario_count)
 assert s==365
 marg=marginal_samples(q[['q10','q50','q90']].to_numpy(),s)
 # Frozen dependence study seed and sampler. In June the selected residual coefficient
 # is zero, so the fitted correlation drops out. No forecasts or outcomes are simulated.
 assert alpha==0
 R=delivery_correlation(np.eye(24),q.index.tz_convert('Europe/Paris').hour)
 normals=np.random.default_rng(20261023+int(day.strftime('%Y%m%d'))).normal(size=marg.shape)
 samples=rearrange(marg,R,normals)
 assert hashlib.sha256(normals.tobytes()).hexdigest()==af.normals_sha256
 assert hashlib.sha256(samples.tobytes()).hexdigest()==af.scenarios_sha256
 assert np.array_equal(np.sort(samples,axis=0),marg)
 # The deterministic impact and cost cancel in centred returns. This check links the
 # archived net position to this very matrix without rerunning a solver.
 intraday=hrs.loc[q.index]
 spreads=samples @ intraday.net_offer_mw.to_numpy()
 centred=spreads-spreads.mean()
 expected=daily.loc[date,'expected_profit_eur']
 loss=expected_shortfall_loss(-centred-expected)
 valid(loss,daily.loc[date,'expected_cvar_loss_eur'],date+' implied CVaR EUR',.0001)
 audit['days'][date]={'paths':s,'horizon':len(q),'weight_in_dependence_selector':float(alpha),'matrix_matches_archive':True,'cv_loss':float(loss)}
 outer=np.quantile(samples,[.1,.9],axis=0,method='linear')
 sc=pd.DataFrame({'delivery_time':q.delivery_time,'mean':samples.mean(axis=0),'p10':outer[0],'p90':outer[1]})
 scenario_summary.append(sc.reset_index())
save(pd.concat(scenario_summary,ignore_index=True),'trajectories','FR, 365 baseline scenarios per delivery day. Hourly ensemble mean and empirical 10th and 90th percentiles (linear interpolation), distinct from individual model quantiles.')
# Preserve the archived June ex-post example with its own unambiguous UTC clock.
flow_names=['Hydrology','Load','Renewables','Regional coupling','Fuel & carbon','Nuclear']
for m in ['FR','ES']:
 src=ts(read(FIGARCH/(m+'_hourly_grouped_contributions.csv')))
 t=src.loc[pd.date_range('2023-06-19',tz='UTC',freq='h',periods=96)].copy().rename_axis('timestamp_utc')
 valid(t[flow_names].sum(axis=1),t.prediction_eur_mwh-t.baseline_eur_mwh,m+' Shapley Flow additivity EUR/MWh',3.e-5)
 valid(t.actual_eur_mwh,P.loc[t.index,'price_da_'+m],m+' prices ex post',1e-4)
 t['fitted_minus_baseline']=t.prediction_eur_mwh-t.baseline_eur_mwh
 save(t[flow_names+['baseline_eur_mwh','prediction_eur_mwh','fitted_minus_baseline']].reset_index(),'regional_'+m,'Signed grouped incoming edge credits. Four archived UTC days, 19–22 June, EUR/MWh. Model residual is not a Shapley contribution. Lines denote fitted minus baseline. Separate from held-out errors.')
F=read(A/'kernelshap_feature_groups.csv')
T=read(A/'windowshap_price_history.csv')
indices=['market','month','delivery_date','state']
def summarise(df,levels,n):
 gb=df.groupby(indices)
 assert (gb[levels].nunique()==n).all()
 assert (gb.size()==n).all()
 assert (gb.prediction_eur_mwh.nunique()==1).all() and (gb.baseline_eur_mwh.nunique()==1).all()
 valid(gb.shap_eur_mwh.sum()+gb.baseline_eur_mwh.first(),gb.prediction_eur_mwh.first(),levels+' additivity',1e-8)
 return gb.prediction_eur_mwh.first().sort_index()
attr=summarise(F,'feature_group',8)
attr2=summarise(T,'window',7)
assert attr.index.equals(attr2.index)
valid(attr,attr2,'same explained target in both attributions',1e-8)
assert len(attr)==48
comparisons=[]
for m in ('FR','ES'):
 series=attr.loc[m].rename('attribution').reset_index().set_index('delivery_date')
 bench=graph if m=='FR' else ts(read(inputs['Graph-TailSHAPformer']/'ES_predictions_calibrated.csv'))
 series['main_daily_median_average']=bench.groupby('date').q50.mean().reindex(series.index)
 series['difference']=series.attribution-series.main_daily_median_average
 comparisons.append(series.assign(market=m).reset_index())
compare=pd.concat(comparisons,ignore_index=True)
assert not compare.isna().any().any()
flag=compare.difference.abs()>.001
audit['cross_archive']={'tolerance_eur_mwh':.001,'mismatches':int(flag.sum()),'total':len(compare),'max_abs_eur_mwh':float(compare.difference.abs().max()),'dates':compare.loc[flag].to_dict('records')}
compare.to_csv(WORK/'explained_target_check.csv',index=False,encoding='utf-8-sig')
assert int(flag.sum())==8
save(F[F.market=='FR'],'attributes_FR','All 24 FR day–state pairs for the attribution checkpoints, separate from main benchmark. Absolute SHAP grouped by feature, averaged separately over 12 typical and 12 extreme-price days, EUR/MWh.')
save(T[T.market=='FR'],'windows_FR','Same targets with covariates held fixed. Seven non-overlapping windows of 24 h before delivery. Window 7 is most recent.')
audit['totals']={'mean_portfolio_profit_EUR':float(daily.realised_profit_eur.mean()),'FR_graph_MAE':float((graph.actual-graph.q50).abs().mean()),'date_count':len(daily),'hour_count':len(hrs),'explanations':len(compare),'June_days':7}
(WORK/'traceability.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
# Compare every plotted value with the release, accounting for CSV round-off.
for name in sorted(audit['data']):
    left=pd.read_csv(DATA/(name+'.csv'))
    right=pd.read_csv(BASE/'source_data'/(name+'.csv'))
    pd.testing.assert_frame_equal(left,right,check_dtype=False,atol=1e-7,rtol=1e-11)
print("Figure 1 verified", audit['totals'])
