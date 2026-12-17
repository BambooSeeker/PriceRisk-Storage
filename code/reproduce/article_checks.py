"""Reproduce the mechanism comparisons and cross-check all released figure assets."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT/'experiments'
DEP = EXP/'MECH-05-dependence-selection/results/annual_20261023'
REF = ROOT/'reference'
DATA = REF/'source-data'


def schedule_check(out):
    """Price-taking schedules under two dependence models and the median-price reference."""
    from run_dec01 import optimize_dispatch, Battery

    f = EXP/'ABL-MATCHED-20261006/results/matched_20261006/ES_full_predictions.csv'
    source = pd.read_csv(f)
    source['utc'] = pd.to_datetime(source.timestamp_utc, utc=True)
    source = source.set_index('utc').sort_index()
    assert source.index.is_unique
    files = sorted((DEP/'monthly').glob('ES_Graph-matched-full_2023-??_hourly.csv'))
    assert len(files) == 12
    daily = pd.read_csv(DEP/'daily_metrics.csv')
    keep = (daily.market == 'ES') & (daily.model == 'Graph-matched-full') & (daily.risk_weight == .5)
    totals = daily[keep].pivot(index='date', columns='arm', values='realised_profit_eur')
    rows = []
    for file in files:
        trades = pd.read_csv(file)
        trades = trades[trades.risk_weight == .5].copy()
        trades['utc'] = pd.to_datetime(trades.timestamp_utc, utc=True)
        trades['injection'] = trades.discharge_mw - trades.charge_mw
        by_hour = trades.pivot(index=['date','utc'], columns='arm', values='injection').sort_index()
        for date, day in by_hour.groupby(level=0):
            price = source.loc[day.index.get_level_values('utc')]
            assert price.date.eq(date).all() and len(day) in [23, 24, 25]
            ref = optimize_dispatch(price.q50.to_numpy(), Battery())
            idle = np.abs(ref['discharge_mw']-ref['charge_mw']) <= 1e-6
            old = day.legacy.to_numpy()
            new = day.residual.to_numpy()
            changed = np.abs(new-old) > 1e-6
            gain = (new-old)@price.actual.to_numpy() - 5*(np.abs(new)-np.abs(old)).sum()
            np.testing.assert_allclose(gain, totals.at[date,'residual']-totals.at[date,'legacy'], atol=1e-7,rtol=0)
            rows.append(dict(date=date, periods=len(day), changed=changed.any(),
                             changed_in_idle=(idle & changed).any(), profit_change_eur=gain))
    df = pd.DataFrame(rows)
    assert df.date.nunique()==365 and df.periods.sum()==8760
    assert df.changed.sum()==332 and df.changed_in_idle.sum()==272
    df.to_csv(out/'es_graph_schedule_changes.csv',index=False)
    return dict(changed_days=int(df.changed.sum()), changed_on_idle_days=int(df.changed_in_idle.sum()))


def attribution_check(out,shap):
    from audit_existing_mechanisms import attribution, support_partition
    attribution(out)
    support_partition(out)
    for name in ('normalised_attribution_summary','support_profit_contributions'):
        a = pd.read_csv(out/f'{name}.csv')
        b = pd.read_csv(DATA/f'audit_{name}.csv')
        pd.testing.assert_frame_equal(a,b,atol=1e-7,rtol=1e-10)
    p = b[(b.market=='ES')&(b.policy=='nonlinear_epqc')&(b.power_mw==2000)&(b.response=='primary')]
    p = p.set_index('support_category').loc[['both_policies_within_support','injection_crosses_support','baseline_outside']]
    assert list(p.hours)==[8061,53,646]
    np.testing.assert_allclose(p.mean_contribution_eur_day/1000,[11.16,7.57,-6.13],atol=.005,rtol=0)
    assert round(p.mean_contribution_eur_day.sum()/1000,2)==12.6
    k = ['market','month']
    x = pd.read_csv(EXP/'MECH-03-graph-shap-attribution/results/predictive_shap_20260918/windowshap_price_history.csv')
    tail = x[x.state=='tail']
    w = tail.pivot(index=k,columns='hours_before_delivery',values='shap_eur_mwh').abs()
    assert not w.isna().any().any() and w.shape==(24,7)
    assert (w.idxmax(axis=1)=='24-1').sum()==21
    spain = shap[(shap.market=='ES')&(shap.state=='tail')]
    y = spain.pivot(index='month',columns='feature_group',values='shap_eur_mwh').abs()
    assert y.idxmax(axis=1).value_counts().to_dict()=={'residual_load':7,'historical_price':5}
    w.idxmax(axis=1).rename('leading_window_hours').to_csv(out/'price_windows.csv')
    return dict(recent_window_leads=21,selected_extreme_days=len(w),spanish_residual_load_leads=7,
                support_hours=int(p.hours.sum()),support_categories=len(b))


def verify_extra(out,ds,shap):
    m = json.loads((REF/'figure_manifest.json').read_text(encoding='utf-8'))
    assert [a['figure'] for a in m]==list(range(1,13))
    for obj in m:
        assert hashlib.sha256((ROOT/obj['path']).read_bytes()).hexdigest()==obj['sha256']
    result = dict(figure_files=len(m))
    result.update(schedule_check(out))
    result.update(weekly_dispatch(out))
    result.update(profit_bridge(out))
    result.update(attribution_check(out,shap))
    active = ds[ds.risk_weight==.5].set_index(['market','model','arm'])
    d = active.xs('residual',level='arm') - active.xs('legacy',level='arm')
    assert len(d)==6 and (d.energy_score<0).all() and (d.projected_profit_crps<0).all()
    assert (d.mean_profit_eur_day<0).sum()==4
    d.to_csv(out/'dependence_contrasts.csv')
    result.update(lower_profit_crps=len(d),lower_mean_profit=int((d.mean_profit_eur_day<0).sum()))
    return result

def weekly_dispatch(out):
    """Match the local hours in Figs. 5–7 to the risk-neutral daily profits."""
    daily = pd.read_csv(DATA/'risk_daily_all_models.csv')
    ref = daily[daily.risk_weight.eq(0)].set_index(['market','model','date']).realized_profit_eur
    rows = []
    for m in ['FR','ES']:
        w = pd.read_csv(ROOT/'figures/source/Figs_05_07'/f'{m}_03-09_April_2023.csv')
        assert len(w)==840 and w.scenario_count.eq(365).all() and w.market.eq(m).all()
        w = w.sort_values(['model','date','hour'])
        assert w.groupby(['date','model']).size().eq(24).all()
        assert w.scenario_q10_eur_mwh.le(w.scenario_q90_eur_mwh).all()
        ch,dis = w.stochastic_charge_mw,w.stochastic_discharge_mw
        assert (np.minimum(ch,dis)<1e-6).all()
        energy = (.95*ch-dis/.95).groupby([w.date,w.model]).cumsum()
        np.testing.assert_allclose(energy,w.stochastic_soc_mwh,atol=1e-6,rtol=0)
        np.testing.assert_allclose(energy.groupby([w.date,w.model]).last(),0.,atol=1e-6,rtol=0)
        w['profit'] = w.actual_price_eur_mwh*(dis-ch)-5*(dis+ch)
        rows.append(w.groupby(['market','model','date']).profit.sum())
    profits = pd.concat(rows)
    assert len(profits)==70
    np.testing.assert_allclose(profits,ref.reindex(profits.index),rtol=0,atol=1e-6)
    profits.to_csv(out/'example_week_profit.csv')
    return dict(weekly_schedules=len(profits))


def profit_bridge(out):
    """Separate the gain within each policy from the difference between policies."""
    source = EXP/'DEC-06-joint-risk-feedback/results/annual_numerical_revision_20261023'
    data = pd.read_csv(source/'daily_metrics.csv')
    hist = data[data.arm.eq('legacy') & data.settlement.eq('independent_gbt')]
    records = []
    for m in ['FR','ES']:
        a = hist[hist.market.eq(m)].groupby(['policy','risk_weight'])[
            ['realised_profit_eur','impact_cost_eur','throughput_cost_eur','gross_no_impact_eur']].mean()
        delta = a.xs(.5,level=1)-a.xs(0.,level=1)
        t,l = delta.loc['price_taker'],delta.loc['linear_pqc']
        gap = t.realised_profit_eur-l.realised_profit_eur
        saved = l.impact_cost_eur-t.impact_cost_eur
        assert abs(gap-(t.gross_no_impact_eur-l.gross_no_impact_eur+
                        l.throughput_cost_eur-t.throughput_cost_eur+saved))<1e-6
        records.append(dict(market=m,lower_increment_pct=100*gap/t.realised_profit_eur,
                            gap_eur_day=gap,smaller_impact_saving_eur_day=saved,
                            advantage_at_half_eur_day=a.loc[('linear_pqc',.5),'realised_profit_eur']-
                            a.loc[('price_taker',.5),'realised_profit_eur']))
    b = pd.DataFrame(records)
    assert list(b.lower_increment_pct.round())==[83,93]
    np.testing.assert_allclose(b[['gap_eur_day','smaller_impact_saving_eur_day','advantage_at_half_eur_day']]/1000,
                               [[8.05,6.59,6.04],[13.23,12.04,9.16]],atol=.005,rtol=0)
    b.to_csv(out/'linear_feedback_costs.csv',index=False)
    return dict(price_impact_decompositions=len(b))
