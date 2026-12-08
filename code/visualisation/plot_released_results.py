"""Data-driven verification plots from the final released forecasts and decisions."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reproduced/plots')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.linewidth':.6,'savefig.dpi':300})
    model=ROOT/'experiments/MODEL-01-deep-probabilistic-baseline/results/modern_probability/calibrated_correction_20260918'
    paths={'Chronos-2 LoRA':model/'chronos2_lora_rolling_2023',
      'Graph-TailSHAPformer':ROOT/'experiments/MODEL-02-causal-tailshapformer/results/rolling_2023_correction_20260918'}
    for market in ['FR','ES']:
        for name,path in paths.items():
            d=pd.read_csv(path/f'{market}_predictions_calibrated.csv')
            d['date']=pd.to_datetime(d.date)
            d=d[(d.date>='2023-06-01')&(d.date<'2023-06-08')].copy()
            t=range(len(d));fig,ax=plt.subplots(figsize=(6,2.25))
            ax.fill_between(t,d.q10,d.q90,color='#85b8df',alpha=.5,label='q10–q90')
            ax.plot(t,d.actual,color='#222222',lw=.8,label='Observed')
            ax.plot(t,d.q50,color='#c33b32',lw=.85,label='q50')
            ax.set(xlabel='Delivery hour from 1 June 2023',ylabel='Price (EUR/MWh)',xlim=(0,len(d)-1))
            ax.legend(frameon=False,ncol=3,loc='upper right',fontsize=7)
            fig.tight_layout();fig.savefig(a.output/f'{market}_{name.replace(" ","_")}.pdf');plt.close(fig)
            d.to_csv(a.output/f'{market}_{name.replace(" ","_")}_source.csv',index=False)
    risk=pd.read_csv(ROOT/'reference/source-data/risk_response_all_models.csv')
    colors=['#3b7a9e','#d58b27','#52965b','#8c61a9','#c45453']
    for market,g in risk.groupby('market'):
        fig,ax=plt.subplots(figsize=(5.5,3.2))
        for (name,d),color in zip(g.groupby('model'),colors):
            d=d.sort_values('risk_weight');ax.plot(d.mean_profit,d.p5_profit,'o-',ms=3,lw=.8,color=color,label=name)
        ax.set(xlabel='Mean realised profit (EUR/day)',ylabel='P5 realised profit (EUR/day)')
        ax.legend(frameon=False,fontsize=7);fig.tight_layout();fig.savefig(a.output/f'{market}_risk_response.pdf');plt.close(fig)

if __name__=='__main__':main()
