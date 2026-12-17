"""Reproduce Figs. 5, 6 and 7 using the archived local delivery hours for 3–9 April 2023.
Run python plot_week.py with numpy, pandas and matplotlib. Install Times New Roman for matching typography.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent
MODELS=['Graph-TailSHAPformer','PatchTST-quantile','Chronos-2 LoRA','TFT-quantile','iTransformer-quantile']
LABELS=['Graph-TailSHAPformer','PatchTST','Chronos-2 LoRA','TFT','iTransformer']
def load_hourly(market):
    w=pd.read_csv(OUT/(market+'_03-09_April_2023.csv'), parse_dates=['timestamp'])
    assert len(w)==840 and set(w.model)==set(MODELS)
    assert w.groupby('model').timestamp.nunique().eq(168).all()
    return w.sort_values(['model','timestamp'])
def save(fig,num,tight=True):
    crop={'bbox_inches':'tight','pad_inches':0.025} if tight else {}
    for typ in ('png','pdf','svg'):
        fig.savefig(OUT / f'Fig_{num:02}.{typ}', dpi=600, **crop)
    plt.close(fig)
BLUE = "#0173B2"
YELLOW = "#DE8F05"
ORANGE = "#D55E00"
GREEN = "#029E73"
PURPLE = "#CC78BC"
SOC_PURPLE = "#6F4E7C"
BLACK = "#222222"
LIGHT_GRID = "#DEDEDE"
MODEL_COLORS = [BLUE, YELLOW, GREEN, ORANGE, PURPLE]
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.fontsize": 7.5,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "#9A9A9A",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
def forecast_figure(market: str, number: int):
    data = load_hourly(market)
    data = data[data.timestamp.between("2023-04-03", "2023-04-09 23:00")]
    fig, ax = plt.subplots(figsize=(7.05, 3.25))
    for index, model in enumerate(MODELS):
        part = data[data.model.eq(model)]
        ax.fill_between(
            part.timestamp,
            part.scenario_q10_eur_mwh,
            part.scenario_q90_eur_mwh,
            color=MODEL_COLORS[index],
            alpha=0.125,
            linewidth=0,
            zorder=1,
        )
        ax.plot(part.timestamp, part.scenario_mean_eur_mwh, color=MODEL_COLORS[index], lw=0.92, zorder=3)
    observed = data[data.model.eq(MODELS[0])]
    ax.plot(observed.timestamp, observed.actual_price_eur_mwh, color=BLACK, lw=0.92, zorder=6)
    ax.scatter(
        observed.timestamp,
        observed.actual_price_eur_mwh,
        s=4.2,
        color=BLACK,
        marker="s",
        zorder=7,
        rasterized=False,
    )
    handles = [Line2D([], [], color=color, lw=1.3, label=label) for color, label in zip(MODEL_COLORS, LABELS)]
    handles.append(Line2D([], [], color=BLACK, marker="s", lw=0.9, ms=3, label="Observed price"))
    ax.legend(handles=handles, loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.8)
    ax.set_ylabel("Day-ahead price (EUR/MWh)")
    ax.set_xlabel("Local delivery time (CEST)")
    ax.set_xlim(data.timestamp.min(), data.timestamp.max())
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", color="#D1D1D1", lw=0.45)
    ax.grid(axis="y", color="#E4E4E4", lw=0.35)
    ax.set_axisbelow(True)
    lo,hi=ax.get_ylim()
    ax.set_ylim(lo,hi+0.115*(hi-lo))
    fig.tight_layout(pad=0.55)

    save(fig,number)

def dispatch_figure():
    data=load_hourly("ES")
    data = data[(data.model.eq(MODELS[0])) & data.date.between("2023-04-03", "2023-04-09")].copy()
    data = data.sort_values(["date", "hour"])
    data["sequence_hour"] = np.arange(len(data))
    x = data.sequence_hour.to_numpy()

    charge = data.stochastic_charge_mw.to_numpy()
    discharge = data.stochastic_discharge_mw.to_numpy()
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(7.05, 5.05),
        sharex=True,
        gridspec_kw={"height_ratios": [1.16, 0.92, 0.82], "hspace": 0.10},
    )
    price_ax, power_ax, soc_ax = axes

    q10 = data.scenario_q10_eur_mwh.to_numpy()
    q90 = data.scenario_q90_eur_mwh.to_numpy()
    mean = data.scenario_mean_eur_mwh.to_numpy()
    observed = data.actual_price_eur_mwh.to_numpy()
    price_ax.fill_between(x, q10, q90, color=BLUE, alpha=0.17, linewidth=0, label="10th–90th percentiles")
    price_ax.plot(x, mean, color=ORANGE, lw=0.92, label="Scenario mean", zorder=3)
    price_ax.plot(x, observed, color=BLACK, lw=0.88, ls="--", label="Observed price", zorder=4)
    price_ax.set_ylabel("Price\n(EUR/MWh)")
    lo,hi=price_ax.get_ylim()
    price_ax.set_ylim(lo,hi+.17*(hi-lo))
    price_ax.legend(loc="upper center", ncol=3, columnspacing=1.05, handlelength=2.0, borderaxespad=0.45)

    power_ax.bar(x, discharge, width=0.72, color=ORANGE, edgecolor="white", linewidth=0.12, label="Discharge", zorder=3)
    power_ax.bar(x, -charge, width=0.72, color=YELLOW, edgecolor="none", label="Charge", zorder=3)
    power_ax.axhline(0, color=BLACK, lw=0.58)
    power_ax.axhline(1, color="#7A7A7A", lw=0.48, ls=":", zorder=1)
    power_ax.axhline(-1, color="#7A7A7A", lw=0.48, ls=":", zorder=1)
    power_ax.set_ylim(-1.14, 1.55)
    power_ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    power_ax.set_ylabel("Battery power\n(MW)")
    power_ax.legend(loc="upper center", ncol=2, columnspacing=1.1, handlelength=1.5, borderaxespad=0.42)

    soc_ax.plot(x, 100 * data.stochastic_soc_mwh.to_numpy(), color=SOC_PURPLE, lw=1.03, label="SOC")
    soc_ax.fill_between(x, 0, 100 * data.stochastic_soc_mwh.to_numpy(), color=SOC_PURPLE, alpha=0.075, linewidth=0)
    soc_ax.axhline(0, color="#7A7A7A", lw=0.48, ls=":")
    soc_ax.axhline(100, color="#7A7A7A", lw=0.48, ls=":")
    soc_ax.set_ylim(-4, 104)
    soc_ax.set_yticks([0, 25, 50, 75, 100])
    soc_ax.set_ylabel("SOC (%)")


    for ax in axes:
        ax.set_xlim(-0.8, 167.8)
        ax.grid(color=LIGHT_GRID, lw=0.35)
        ax.set_axisbelow(True)
        for boundary in np.arange(24, 168, 24):
            ax.axvline(boundary - 0.5, color="#B7B7B7", lw=0.42, ls="--", zorder=0)
    soc_ax.set_xticks(
        np.arange(12, 168, 24),
        ["Mon\n3 Apr", "Tue\n4 Apr", "Wed\n5 Apr", "Thu\n6 Apr", "Fri\n7 Apr", "Sat\n8 Apr", "Sun\n9 Apr"],
    )
    soc_ax.set_xlabel("Local delivery day (CEST)")
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.115, top=0.985)

    save(fig,7,tight=False)
if __name__=='__main__':
    forecast_figure('FR',5)
    forecast_figure('ES',6)
    dispatch_figure()
