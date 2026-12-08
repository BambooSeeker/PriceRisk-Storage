"""Run locked DEC-03 lower-tail CVaR-MILP on the unified 2023 panel."""
from __future__ import annotations
import hashlib, json, platform, subprocess, sys
from dataclasses import asdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "dec_01"))
from run_dec01 import Battery, constraint_residual, optimize_dispatch, settlement
sys.path.insert(0, str(ROOT / "code" / "dec_02"))
from run_dec02 import complete_price_days, residual_history, historical_scenarios, circular_block_bootstrap

HOURS=24; ALPHA=0.95; WEIGHTS=(0.0,0.25,0.5,1.0); SEED=20260907; TOL=1e-7
PANEL_SHA256="6294e479fce8d7100392032517e65f3e8fe6eb89651ec9a8c0f0929a3a90ce22"
MODEL_NAME="JointResidualScenario365 -> lower-tail CVaR-MILP"

def sha256(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): d.update(b)
    return d.hexdigest()

def optimize_cvar(scenarios, risk_weight, battery, alpha=ALPHA):
    s=np.asarray(scenarios,float)
    if s.ndim!=2 or s.shape[0]<1 or s.shape[1]<1 or not np.isfinite(s).all():
        raise ValueError("scenarios shape")
    n,hours=s.shape
    ch=slice(0,hours); dis=slice(hours,2*hours); soc=slice(2*hours,3*hours); mode=slice(3*hours,4*hours); eta=4*hours; exc=slice(eta+1,eta+1+n); nv=exc.stop
    mean=s.mean(axis=0); c=np.zeros(nv); c[ch]=mean+battery.degradation_eur_per_mwh_throughput; c[dis]=-mean+battery.degradation_eur_per_mwh_throughput
    if risk_weight: c[eta]=risk_weight; c[exc]=risk_weight/((1-alpha)*n)
    lo=np.r_[np.zeros(4*hours),-np.inf,np.zeros(n)]; hi=np.r_[np.full(hours,battery.power_mw),np.full(hours,battery.power_mw),np.full(hours,battery.capacity_mwh),np.ones(hours),np.inf,np.full(n,np.inf)]
    integ=np.zeros(nv); integ[mode]=1; eq=[]
    for h in range(hours):
        row=np.zeros(nv); row[soc.start+h]=1; row[ch.start+h]=-battery.charge_efficiency; row[dis.start+h]=1/battery.discharge_efficiency
        if h: row[soc.start+h-1]=-1
        eq.append(row)
    row=np.zeros(nv); row[soc.stop-1]=1; eq.append(row)
    ineq=[]; ub=[]
    for h in range(hours):
        row=np.zeros(nv); row[ch.start+h]=1; row[mode.start+h]=-battery.power_mw; ineq.append(row); ub.append(0)
        row=np.zeros(nv); row[dis.start+h]=1; row[mode.start+h]=battery.power_mw; ineq.append(row); ub.append(battery.power_mw)
    if risk_weight:
        for i,p in enumerate(s):
            row=np.zeros(nv); row[ch]=p+battery.degradation_eur_per_mwh_throughput; row[dis]=-p+battery.degradation_eur_per_mwh_throughput; row[eta]=-1; row[exc.start+i]=-1; ineq.append(row); ub.append(0)
    res=milp(c,integrality=integ,bounds=Bounds(lo,hi),constraints=[LinearConstraint(np.asarray(eq),0,0),LinearConstraint(np.asarray(ineq),-np.inf,ub)],options={"time_limit":30})
    if not res.success: raise RuntimeError(res.message)
    x=res.x; losses=s@(x[ch]-x[dis])+battery.degradation_eur_per_mwh_throughput*np.sum(x[ch]+x[dis]); var=float(np.quantile(losses,alpha,method="higher")); tail=losses[losses>=var]
    return {"charge_mw":x[ch],"discharge_mw":x[dis],"soc_mwh":x[soc],"throughput_mwh":float(np.sum(x[ch]+x[dis])),"scenario_expected_profit_eur":float(-losses.mean()),"scenario_loss_var":var,"scenario_loss_cvar":float(tail.mean())}

def q05(v): return float(np.quantile(np.asarray(v,float),0.05,method="linear"))

def plot_frontier(summary, out):
    fig,ax=plt.subplots(figsize=(6.0,4.0));
    for market, rows in summary.items():
        x=[r["realized_mean_daily_profit_eur"] for r in rows]; y=[r["realized_5pct_daily_profit_eur"] for r in rows]; ax.plot(x,y,marker="o",label=market)
        for r in rows: ax.annotate(f"λ={r['risk_weight']:.2g}",(r["realized_mean_daily_profit_eur"],r["realized_5pct_daily_profit_eur"]),fontsize=8)
    ax.set(xlabel="Mean realized daily profit (EUR)",ylabel="5% daily profit quantile (EUR)",title="DEC-03 realized risk-return frontier"); ax.legend(); fig.savefig(out/"risk_return_frontier.png",dpi=300,bbox_inches="tight"); fig.savefig(out/"risk_return_frontier.pdf",bbox_inches="tight"); plt.close(fig)

def main():
    panel=ROOT/"data/processed/rep_04/core_forecast_decision_panel.parquet"; out=ROOT/"experiments/DEC-03-cvar-milp/results"; (out/"figures").mkdir(parents=True,exist_ok=True)
    if sha256(panel)!=PANEL_SHA256: raise RuntimeError("panel hash mismatch")
    battery=Battery(); rng=np.random.default_rng(SEED); all_metrics={}; all_bootstrap={}; summary={}; figure_files=[]
    for market in ("FR","ES"):
        dec01=ROOT/"experiments/DEC-01-point-milp-oracle/results"; d1h=pd.read_csv(dec01/f"DEC-01_{market}_hourly_actual_forecast_dispatch.csv",parse_dates=["timestamp_utc","date"]); d1d=pd.read_csv(dec01/f"DEC-01_{market}_daily_metrics.csv",parse_dates=["date"]).set_index("date")
        days=complete_price_days(panel,market); resids=residual_history(days); rows=[]; hourly=[]; audits=[]
        for day,g in d1h.groupby("date",sort=True):
            day=pd.Timestamp(day); actual=g.actual_price_eur_mwh.to_numpy(float); forecast=g.forecast_price_eur_mwh.to_numpy(float); scenarios,sd=historical_scenarios(day,forecast,resids)
            policies={w:optimize_cvar(scenarios,w,battery) for w in WEIGHTS}; oracle=optimize_dispatch(actual,battery); oracle_profit=settlement(oracle,actual,battery)[0]; point={"charge_mw":g.point_charge_mw.to_numpy(float),"discharge_mw":g.point_discharge_mw.to_numpy(float),"soc_mwh":g.point_soc_mwh.to_numpy(float)}; point_profit=settlement(point,actual,battery)[0]
            if max(abs(np.asarray(policies[0][k])-np.asarray(optimize_dispatch(scenarios.mean(axis=0),battery)[k])).max() for k in ("charge_mw","discharge_mw","soc_mwh"))>TOL: raise AssertionError("lambda=0 mismatch")
            row={"market":market,"date":day,"point_profit_eur":point_profit,"oracle_profit_eur":oracle_profit}
            for w,p in policies.items():
                prof=settlement(p,actual,battery)[0]; loss=np.array([settlement(p,x,battery)[0] for x in scenarios]); row[f"profit_lambda_{w:g}"]=prof; row[f"regret_lambda_{w:g}"]=oracle_profit-prof; row[f"throughput_lambda_{w:g}"]=p["throughput_mwh"]; row[f"exante_profit_lambda_{w:g}"]=p["scenario_expected_profit_eur"]; row[f"exante_cvar_loss_lambda_{w:g}"]=p["scenario_loss_cvar"]
                if w==0: row["stochastic_profit_eur"]=prof
                for h,t in enumerate(pd.to_datetime(g.timestamp_utc,utc=True)): hourly.append({"market":market,"date":day,"timestamp_utc":t,"hour":h,"risk_weight":w,"model":MODEL_NAME,"actual_price_eur_mwh":actual[h],"d7_forecast_eur_mwh":forecast[h],"scenario_mean_eur_mwh":scenarios[:,h].mean(),"scenario_q10_eur_mwh":np.quantile(scenarios[:,h],.1),"scenario_q90_eur_mwh":np.quantile(scenarios[:,h],.9),"charge_mw":p["charge_mw"][h],"discharge_mw":p["discharge_mw"][h],"soc_mwh":p["soc_mwh"][h],"scenario_count":len(sd)})
            rows.append(row); audits.append({"market":market,"target_date":day,"scenario_count":len(sd),"oldest_residual_date":sd[0],"newest_residual_date":sd[-1],"strictly_historical":sd[-1]<day})
        daily=pd.DataFrame(rows).set_index("date").sort_index(); hdf=pd.DataFrame(hourly); adf=pd.DataFrame(audits); daily.to_csv(out/f"DEC-03_{market}_daily_metrics.csv"); hdf.to_csv(out/f"DEC-03_{market}_hourly_actual_forecast_cvar.csv",index=False); adf.to_csv(out/f"DEC-03_{market}_scenario_pool_audit.csv",index=False)
        if not adf.strictly_historical.all() or adf.scenario_count.min()<300: raise AssertionError("scenario gate")
        market_rows=[]
        for w in WEIGHTS:
            key=f"profit_lambda_{w:g}"; diff=daily[key]-daily["profit_lambda_0"]; boot=circular_block_bootstrap(diff.to_numpy(),rng); all_bootstrap[f"{market}_lambda_{w:g}"]=boot; market_rows.append({"risk_weight":w,"realized_total_profit_eur":float(daily[key].sum()),"realized_mean_daily_profit_eur":float(daily[key].mean()),"realized_5pct_daily_profit_eur":q05(daily[key]),"negative_profit_days":int((daily[key]<0).sum()),"oracle_total_profit_eur":float(daily.oracle_profit_eur.sum()),"oracle_gap_fraction":float((daily.oracle_profit_eur.sum()-daily[key].sum())/daily.oracle_profit_eur.sum()),"mean_daily_regret_eur":float(daily[f"regret_lambda_{w:g}"].mean()),"bootstrap_vs_lambda0":boot})
        summary[market]=market_rows; all_metrics[market]={"market":market,"model":MODEL_NAME,"days":len(daily),"scenario_count_min":int(adf.scenario_count.min()),"lambda_results":market_rows,"point_total_profit_eur":float(daily.point_profit_eur.sum()),"oracle_total_profit_eur":float(daily.oracle_profit_eur.sum())}
        # representative actual/forecast envelope for lambda 1 and cumulative profit panel
        figdir=out/"figures"; ex=hdf[hdf.risk_weight==1.0].groupby("date").first(); day=daily[f"regret_lambda_1"].idxmax(); fr=hdf[(hdf.risk_weight==1.0)&(hdf.date==day)].sort_values("hour"); fig,ax=plt.subplots(figsize=(6.75,2.9)); ax.fill_between(fr.hour,fr.scenario_q10_eur_mwh,fr.scenario_q90_eur_mwh,color="#56B4E9",alpha=.22,label="q10-q90"); ax.plot(fr.hour,fr.actual_price_eur_mwh,"o-",color="#0072B2",ms=3,label="Actual"); ax.plot(fr.hour,fr.d7_forecast_eur_mwh,"--",color="#8C8C8C",label="D-7"); ax.plot(fr.hour,fr.scenario_mean_eur_mwh,"--",color="#D55E00",label="Scenario mean"); ax.set(xlabel="Delivery hour (UTC)",ylabel="EUR/MWh",title=f"{market} | CVaR λ=1 highest-regret | {day.date()}"); ax.legend(ncol=2); stem=figdir/f"{market}_cvar_highest_regret_actual_forecast"; fig.savefig(stem.with_suffix(".png"),dpi=300,bbox_inches="tight"); fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight"); plt.close(fig); figure_files.extend([str(stem.with_suffix(".png").relative_to(out)),str(stem.with_suffix(".pdf").relative_to(out))])
    plot_frontier(summary,out/"figures"); figure_files.extend(["figures/risk_return_frontier.png","figures/risk_return_frontier.pdf"])
    (out/"DEC-03_metrics.json").write_text(json.dumps({"experiment":"DEC-03","markets":all_metrics},indent=2),encoding="utf-8"); (out/"DEC-03_bootstrap.json").write_text(json.dumps(all_bootstrap,indent=2),encoding="utf-8")
    man={"experiment":"DEC-03","status_at_run":"running","model_name":MODEL_NAME,"risk_weights":list(WEIGHTS),"alpha":ALPHA,"input_panel":str(panel.relative_to(ROOT)),"panel_sha256":PANEL_SHA256,"numeric_results":["DEC-03_metrics.json","DEC-03_bootstrap.json","DEC-03_FR_daily_metrics.csv","DEC-03_ES_daily_metrics.csv","DEC-03_FR_hourly_actual_forecast_cvar.csv","DEC-03_ES_hourly_actual_forecast_cvar.csv","DEC-03_FR_scenario_pool_audit.csv","DEC-03_ES_scenario_pool_audit.csv"],"figures":figure_files,"battery":asdict(battery),"bootstrap":{"seed":SEED,"resamples":2000,"block_days":7},"code_sha256":sha256(Path(__file__)),"environment":{"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__}}
    (out/"DEC-03_result_manifest.json").write_text(json.dumps(man,indent=2),encoding="utf-8"); print(json.dumps({"experiment":"DEC-03","metrics":all_metrics},indent=2))

if __name__=="__main__": main()
