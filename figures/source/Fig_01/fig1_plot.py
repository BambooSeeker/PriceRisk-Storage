"""Regenerate the section 2.1 data figure at manuscript width from the accompanying CSV files.
Each axis is positioned explicitly to preserve the published draft's accepted layout.
All numbers come from the supplied exports. Sizes in the page layout are mapped to points.
"""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches as mp
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib import font_manager
from matplotlib.path import Path as MplPath

BASE=Path(__file__).resolve().parent
DATA=BASE/'source_data'
STEM=BASE/'fig1'
width_mm=146.50
height_mm=219.75
W,H=1024,1536
k=width_mm/25.4*72/W
dpi=720
_ = font_manager.findfont('Times New Roman',fallback_to_default=False)
mpl.rcParams.update({
 'font.family':['Times New Roman','Arial'],'font.size':6.5,'figure.facecolor':'white',
 'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,
 'text.color':'#101010','axes.edgecolor':'#141414','axes.linewidth':.35,
 'xtick.color':'#101010','ytick.color':'#101010',
 'xtick.direction':'out','ytick.direction':'out',
 'axes.unicode_minus':True,'path.simplify':False,'legend.frameon':False,
 'savefig.transparent':False,'savefig.facecolor':'white',
 'svg.hashsalt':'storage-section-21-figure-1','axes.formatter.useoffset':False})
fig=plt.figure(figsize=(width_mm/25.4,height_mm/25.4),dpi=320,layout=None)
ink='#101010';blue='#007DFF';red='#e9292e';green='#00a924';purple='#8f38e4'
orange='#e58909';pale='#a5d5ff';grey='#525252';teal='#127f9f'
plots={};frame_list=[];labels=[]
def read(name):
    x=pd.read_csv(DATA/(name+'.csv'))
    assert not x.empty and not x.isna().any().any()
    return x
def pt(x,y):return (x/W,1-y/H)
def box(x,y,w,h):return (x/W,1-(y+h)/H,w/W,h/H)
def line(x,y,xx,yy,c=ink,lw=.4,dash=None,z=2):
    art=Line2D([x/W,xx/W],[1-y/H,1-yy/H],lw=lw,color=c,
         solid_capstyle='butt',dash_capstyle='butt',transform=fig.transFigure,zorder=z)
    if dash: art.set_dashes(dash)
    fig.add_artist(art)
def rect(x,y,w,h,c='none',ec=ink,lw=.42,z=1):
    xx,yy,ww,hh=box(x,y,w,h)
    fig.add_artist(mp.Rectangle((xx,yy),ww,hh,facecolor=c,edgecolor=ec,lw=lw,
                                transform=fig.transFigure,zorder=z))
def label(x,y,s,sz=16,anchor='center',bold=False,rot=0,c=ink,tag='text'):
    tx=fig.text(*pt(x,y),s,fontsize=sz*k,ha=anchor,va='center',
      fontweight='bold' if bold else 'normal',color=c,rotation=rot,linespacing=1.02,zorder=8)
    labels.append((tag,tx))
    return tx
def triangle(x,y,angle='down',b=5,h=9):
    coords=([(x,y),(x-b,y-h),(x+b,y-h)] if angle=='down'
       else [(x,y),(x-h,y-b),(x-h,y+b)])
    fig.add_artist(mp.Polygon([pt(a,t) for a,t in coords],closed=True,facecolor=ink,
                              edgecolor=ink,lw=.24,transform=fig.transFigure,zorder=7))
def horizontal(x,y,x2):
    line(x,y,x2-7,y,lw=1.38)
    triangle(x2,y,'right',b=7.2,h=8.1)
def branch(sx,y,fx,end=886):
    dash=(1.65,1.15)
    if sx!=fx:
        line(sx,827,sx,y,lw=.57,dash=dash);line(sx,y,fx,y,lw=.57,dash=dash)
    else:y=827
    line(fx,y,fx,end-4,lw=.57,dash=dash)
    triangle(fx,end,'down',b=4.5,h=8.6)
def draw_frame(x,y,x2,y2,title,sz=18.6):
    rect(x,y,x2-x,y2-y,lw=.54)
    label((x+x2)/2,y+23,title,sz,bold=True,tag='panel')
    frame_list.append((x,y,x2,y2,title))
def style_num(x):
    if abs(x)<1e-10:return '0'
    return ('%g'%x).replace('-','−')
def makeaxis(name,bounds,xlim,ylim,xt,yt,xtl=None,ytl=None,ts=13.65):
    a=fig.add_axes(box(*bounds),label=name,zorder=3,facecolor='white')
    a.set_xlim(*xlim);a.set_ylim(*ylim)
    a.set_xticks(xt,labels=xtl or [style_num(x) for x in xt])
    a.set_yticks(yt,labels=ytl or [style_num(y) for y in yt])
    a.tick_params(axis='both',which='major',labelsize=ts*k,length=1.6,width=.35,pad=1.25)
    a.set_xlim(*xlim);a.set_ylim(*ylim)
    for sp in a.spines.values(): sp.set_linewidth(.35);sp.set_zorder(7)
    a.margins(x=0,y=0)
    plots[name]=(a,bounds)
    return a
def dated(name,bounds,ylim,yt,xlim=(0,167),xt=(0,48,96,144),lab=('19','21','23','25')):
    return makeaxis(name,bounds,xlim,ylim,xt,yt,lab)
def trace(a,series,c=ink,lw=.47,xx=None,dashes=None,z=3):
    v=np.asarray(series,dtype=float)
    if xx is None:xx=np.arange(len(v))
    xl,xh=a.get_xlim();yl,yh=a.get_ylim()
    assert np.isfinite(v).all() and min(v)>=yl-1e-7 and max(v)<=yh+1e-7,(a.get_label(),min(v),max(v),yl,yh)
    assert min(xx)>=xl and max(xx)<=xh
    item,=a.plot(xx,v,color=c,lw=lw,zorder=z,solid_capstyle='round',solid_joinstyle='round')
    if dashes:item.set_dashes(dashes)
def band(a,low,high):
    l=np.asarray(low);u=np.asarray(high)
    assert np.isfinite(l).all() and np.isfinite(u).all() and (l<=u).all()
    assert a.get_ylim()[0]<=l.min() and a.get_ylim()[1]>=u.max()
    a.fill_between(np.arange(len(l)),l,u,facecolor=pale,edgecolor='none',zorder=1)
def key(x,y,s,c,kind='line',sz=15.5,L=24,dashes=None):
    if kind=='box':rect(x,y-5,L,10,c,'none',0,6)
    else:line(x,y,x+L,y,c,.95,dashes,z=6)
    label(x+L+7,y,s,sz,'left')
def yunits(x,y,s,sz=14.7):label(x,y,s,sz,rot=90)
# Geometry retained from the selected four-stage figure.
draw_frame(3,3,247,827,'1. Market data',19.3)
draw_frame(264,3,507,827,'2. Price forecasts',19.3)
draw_frame(524,3,773,827,'3. Storage scheduling',19.15)
draw_frame(790,3,1021,827,'4. Portfolio settlement',19.15)
draw_frame(3,889,351,1533,'A. Regional price formation',19.3)
draw_frame(364,889,715,1533,'B. Forecast attribution',19.3)
draw_frame(728,889,1021,1533,'C. Performance in France',18.9)
# The solid arrows connect the forecast covariates, the Chronos example and its net injection.
for u,y,v in [(247,532,264),(507,532,524),(773,532,790)]:horizontal(u+1,y,v-1)
# Four distinct, directed branches. No line leads from a post-hoc explanation into the optimiser.
branch(125,861,125)
branch(388,866,464)
branch(480,848,784)
branch(927,862,927)
# 1. Realised prices as context, then genuine delivery-day forecasts and scheduled net exports.
m=read('market')
label(125,56,'Observed prices (EUR/MWh)',16.75)
for y,market,title in [(97,'FR','France'),(245,'ES','Spain')]:
    label(143,y-17,title,16.4)
    a=dated('observed_'+market,(48,y,184,100),(-15,202),[0,100,200])
    trace(a,m['price_da_'+market],ink,.6)
label(143,386,'19–25 June 2023',15.35)
label(125,421,'French covariates (GW)',17.35)
components=[('Load forecast','load_da_FR',orange,(28,53),(30,50)),
    ('Wind and solar forecasts','wind_solar_da_FR',green,(-.55,16),(0,15)),
    ('Residual load forecast','residual_load_forecast_FR',blue,(21,46),(25,40)),
    ('Scheduled net exports','net_export_FR',purple,(-1,16),(0,15))]
for j,(heading,feature,col,lim,tick) in enumerate(components):
    y=466+j*86
    label(134,y-16,heading,15.7)
    a=dated('input_'+feature,(42,y,190,49),lim,tick)
    if j<3:a.tick_params(axis='x',labelbottom=False)
    trace(a,m[feature]/1000,col,.47)
label(137,808,'19–25 June 2023',15.25)
# 2. Five alternative forecast sources share units and a common price scale.
f=read('forecasts')
label(385.5,57,'France (EUR/MWh)',16.65)
forecasters=['TFT','PatchTST','iTransformer','Chronos-2 LoRA','Graph-TailSHAPformer']
for model,y in zip(forecasters,(102,233,364,495,626)):
    d=f[f.model==model].reset_index(drop=True)
    assert len(d)==168
    a=dated('fc_'+model,(309,y,183,77),(-70,214),(0,100,200))
    label(397,y-17,model if model!='TFT' else 'TFT-inspired',16.2)
    band(a,d.q10,d.q90)
    trace(a,d.actual,ink,.57)
    trace(a,d.q50,red,.61)
label(398,744,'19–25 June 2023',15.4)
key(282,773,'Observed',ink,L=21)
key(397,773,'Median',red,L=21)
key(294,802,'10th–90th percentiles',pale,kind='box',sz=15.3,L=27)
# 3. Each full baseline trajectory is verified in the data preparation script.
tra=read('trajectories')
op=read('operation')
label(648.5,59,'French portfolio example',16.65)
label(648.5,91,'Chronos-2 LoRA',17)
label(648.5,117,'Hourly price quantiles',15.9)
line(648.5,132,648.5,150,lw=.57);triangle(648.5,155,'down',4.4,8.6)
label(648.5,174,'Joint price trajectories',17.2)
label(648.5,196,'Baseline price (EUR/MWh)',15.65)
a=dated('trajectories',(569,217,189,112),(-48,205),(0,100,200))
band(a,tra.p10,tra.p90);trace(a,tra['mean'],red,.66)
label(664,367,'19–25 June 2023',15.5)
key(548,393,'10th–90th percentiles',pale,'box',15.1,L=26)
key(548,417,'Scenario mean',red,sz=15.3,L=26)
line(648.5,436,648.5,451,lw=.56);triangle(648.5,457,'down',4.4,8.6)
label(648.5,478,'Mean–CVaR optimisation',16.35)
label(648.5,501,'Nonlinear price feedback',16.3)
label(648.5,531,'Power and stored energy',16.35)
zz=op[op.date.between('2023-06-21','2023-06-22')]
assert len(zz)==48
a=makeaxis('dispatch',(573,561,150,119),(0,48),(-1050,1620),(0,12,24,36,48),(-800,0,800,1600),['00','12','00','12','00'],ts=13.5)
label(572,546,'MW',14.1);label(729,546,'MWh',14.1)
for c0,col,sign in [('charge_mw',green,-1),('discharge_mw',red,1)]:
    a.bar(np.arange(48)+.5,zz[c0].to_numpy()*sign,width=.74,align='center',color=col,edgecolor=col,linewidth=.08,zorder=1)
a.axhline(0,color=ink,lw=.37,zorder=2)
right=a.twinx()
right.set_zorder(a.get_zorder()+1);right.patch.set_visible(False)
right.tick_params(axis='x',bottom=False,labelbottom=False)
right.set_ylim(-90,2130);right.set_yticks([0,1000,2000])
right.tick_params(labelsize=13.2*k,length=1.55,width=.35,pad=1.25)
for s in right.spines.values():s.set_visible(False)
trace(right,np.r_[0.,zz.soc_mwh.values],ink,.68,xx=np.arange(49),z=4)
plots['energy']=(right,(573,561,150,119))
label(648.5,717,'21–22 June 2023',15.2)
key(548,747,'Charge (−)',green,'box',15,L=22)
key(548,772,'Discharge (+)',red,'box',15,L=22)
key(548,798,'Stored energy',ink,sz=15,L=22)
# 4. Realised portfolio metrics under the same primary response. Daily costs enter with minus signs.
label(905.5,56,'Net injection (MW)',16.5)
label(905.5,81,'Discharge − charge',15.9)
a=dated('injection',(843,102,164,105),(-1360,1610),[-1000,0,1000])
a.axhline(0,color=grey,lw=.28,zorder=1)
trace(a,op.net_offer_mw,purple,.52)
label(925,245,'19–25 June 2023',15.25)
label(905.5,276,'Estimated price change',16.9)
label(905.5,298,'at settlement (EUR/MWh)',15.35)
af=read('annual_feedback')
a=makeaxis('feedback',(833,319,173,113),(-2330,2330),(-33,30),[-2000,0,2000],[-25,0,25])
a.axhline(0,color=grey,lw=.26,ls='--')
a.axvline(0,color=grey,lw=.26,ls='--')
a.scatter(af.net_offer_mw,af.primary_delta,color='#227cc1',s=.39,marker='o',linewidths=0,alpha=.32,clip_on=True,zorder=3)
label(919,468,'Net injection (MW), 2023',15.15)
label(905.5,502,'Cumulative cash flows',16.75)
label(905.5,523,'(thousand EUR)',15.45)
s=read('settlement')
week=s[s.date.between('2023-06-19','2023-06-25')]
assert len(week)==7
a=makeaxis('cumulative',(844,542,163,98),(0,7),(-260,1190),[1,3,5,7],[0,500,1000],['19','21','23','25'])
for cname,sg,col,style in [('gross_no_impact_eur',1,blue,None),('throughput_cost_eur',-1,orange,[2,1]),('impact_cost_eur',-1,red,[.6,.7]),('realised_profit_eur',1,ink,None)]:
    trace(a,np.r_[0,sg*week[cname].cumsum().to_numpy()/1000],col,.72,dashes=style)
label(919,677,'19–25 June 2023',15.4)
key(811,708,'Gross revenue',blue,L=25)
key(811,736,'− Throughput cost',orange,L=25,dashes=[2,1])
key(811,764,'− Price impact cost',red,L=25,dashes=[.6,.7])
key(811,793,'Net profit',ink,L=25)
# A. The UTC examples belong to an independent ex-post analysis.
label(178,946,'Weather (ERA5), hydrology, generation,',16)
label(178,967,'load, trade, fuel and carbon prices',16)
line(178,986,178,1001,lw=.53);triangle(178,1006)
label(178,1027,'Regional price models (ex post)',16.7)
label(178,1051,'Shapley Flow (EUR/MWh)',16.1)
groups=['Hydrology','Load','Renewables','Regional coupling','Fuel & carbon','Nuclear']
colors=[blue,orange,green,purple,'#a64b26','#999999']
for mkt,yy,title in [('FR',1098,'France'),('ES',1256,'Spain')]:
    v=read('regional_'+mkt)
    label(186,yy-17,title,16.2)
    a=makeaxis('flow_'+mkt,(57,yy,273,107),(0,95),(-85,80),(0,24,48,72),(-75,-25,25,75),['19','20','21','22'])
    pos,neg=np.zeros(len(v)),np.zeros(len(v))
    for g,col in zip(groups,colors):
        up=pos+np.maximum(0,v[g].to_numpy());dn=neg+np.minimum(0,v[g].to_numpy())
        assert up.max()<80 and dn.min()>-85
        a.fill_between(np.arange(len(v)),pos,up,facecolor=col,edgecolor=col,linewidth=.05)
        a.fill_between(np.arange(len(v)),neg,dn,facecolor=col,edgecolor=col,linewidth=.05)
        pos=up;neg=dn
    a.axhline(0,color=ink,linewidth=.36)
    trace(a,v.fitted_minus_baseline,ink,.67)
label(187,1401,'19–22 June 2023 (UTC)',15.5)
for x0,y0,col,txt in [(22,1433,blue,'Hydrology'),(22,1459,orange,'Load'),(22,1485,green,'Renewables'),
                      (173,1433,purple,'Regional coupling'),(173,1459,'#a64b26','Fuel and carbon'),(173,1485,'#999999','Nuclear')]:
    key(x0,y0,txt,col,'box',15.4,L=21)
key(22,1512,'Fitted price minus baseline',ink,sz=15.6,L=21)
# B. Two explanations for the same frozen Graph forecasts, without substituting the
# five-model benchmark or the independently refitted ablation forecasts.
label(539.5,945,'Frozen Graph-TailSHAPformer models',16.4)
label(539.5,969,'France, 12 days per group in 2023',15.8)
line(539.5,984,539.5,999,lw=.52);triangle(539.5,1005)
label(539.5,1025,'Daily mean of hourly median forecasts',16.3)
label(539.5,1050,'Mean absolute SHAP (EUR/MWh)',16.1)
# Day groups share their chart axes. Outlined versus solid marks also distinguish states in greyscale.
def keygroup(x,y,lab,tc,fc):
    rect(x,y-5,21,10,fc,tc,.58,z=6)
    label(x+30,y,lab,15.9,'left')
keygroup(388,1079,'Typical days','#2572ab','#d1e9ff')
keygroup(532,1079,'Extreme-price days','#a33714','#cf5528')
a=read('attributes_FR')
summary=(a.assign(v=a.shap_eur_mwh.abs()).groupby(['feature_group','state']).v.mean().unstack())
order=['historical_price','hour_cycle','residual_load','load','exchange','solar','working_day','wind']
slabels=['Price history','Hour of day','Residual load','Load','Net exports','Solar','Working day','Wind']
summary=summary.reindex(order)
label(540,1110,'KernelSHAP by input group',16.65)
ax=makeaxis('groups',(475,1128,221,166),(0,34),(-.55,7.55),(0,10,20,30),(),ts=14.15)
for y,txt in enumerate(slabels):
    d=7-y
    label(468,1128+166*(7.55-d)/8.1,txt,14.6,'right')
    ax.barh(d+.18,summary.iloc[y]['typical'],height=.30,facecolor='#d1e9ff',edgecolor='#2572ab',lw=.32)
    ax.barh(d-.18,summary.iloc[y]['tail'],height=.30,facecolor='#cf5528',edgecolor='#a33714',lw=.18)
assert summary.notna().all().all() and summary.to_numpy().max()<34
tw=read('windows_FR')
summary=(tw.assign(v=tw.shap_eur_mwh.abs()).groupby(['window','state']).v.mean().unstack()).sort_index()
assert summary.index.tolist()==list(range(1,8)) and summary.to_numpy().max()<=12
label(540,1337,'KernelSHAP by 24-hour price window',16.25)
ax=makeaxis('windows',(416,1359,279,108),(-.52,6.52),(0,12.4),list(range(7)),[0,4,8,12],['7','6','5','4','3','2','1'],ts=14.35)
ax.bar(np.arange(7)-.18,summary.typical,width=.33,facecolor='#d1e9ff',edgecolor='#2572ab',lw=.4)
ax.bar(np.arange(7)+.18,summary['tail'],width=.33,facecolor='#cf5528',edgecolor='#a33714',lw=.25)
label(550,1507,'Days before delivery',16.3)
# C. Distinguish hourly forecast evaluation at observed prices from counterfactual portfolio evaluation.
label(874.5,947,'Graph-TailSHAPformer',17.1)
label(874.5,972,'8,375 delivery hours in 2023',16.25)
label(874.5,996,'Observed and predicted (EUR/MWh)',15.6)
annual=read('annual_forecast')
assert len(annual)==8375
ax=makeaxis('predicted',(800,1021,196,154),(-152,342),(-152,342),[-100,0,100,200,300],[-100,0,100,200,300],ts=13.65)
x0=np.array([-152,342])
ax.plot(x0,x0,color=ink,lw=.47,dashes=[2,1.5],zorder=4)
ax.scatter(annual.actual,annual.q50,color='#268bd4',s=.42,linewidths=0,alpha=.32,zorder=2,clip_on=True)
yunits(748,1098,'Predicted median',15.6)
label(900,1215,'Observed price',15.9)
line(756,1240,996,1240,'#888888',.35)
label(874.5,1269,'French portfolio in stages 3–4',16.65)
label(874.5,1294,'Daily net profit in 2023',16.45)
profit=s.realised_profit_eur.to_numpy()/1000
assert len(profit)==349
ct,edges=np.histogram(profit,bins=30)
assert ct.sum()==349
upper=np.ceil(ct.max()/10.)*10
ax=makeaxis('portfolio_histogram',(793,1324,201,129),(-45,395),(0,upper+2),[0,100,200,300],list(range(0,int(upper)+1,10)),ts=14.0)
ax.bar(edges[:-1],ct,align='edge',width=np.diff(edges),color=teal,edgecolor='white',linewidth=.24,zorder=2)
ax.axvline(profit.mean(),color=red,ls=(0,(3,1.25)),lw=.72,zorder=4)
label(985,1342,'Mean = %.0f'%profit.mean(),15.3,'right')
yunits(750,1388,'Days',15.9)
label(896,1494,'Net profit (thousand EUR)',16.05)
label(896,1516,'349 delivery days',15.2)
# Automatic checks in normalised page coordinates. Every plotted text element must fit.
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
def xybox(art):
    ex=art.get_window_extent(renderer=renderer)
    ww,hh=fig.get_size_inches()*fig.dpi
    return np.array([ex.x0*W/ww,(hh-ex.y1)*H/hh,ex.x1*W/ww,(hh-ex.y0)*H/hh])
alltxt=[(typ,art.get_text(),xybox(art)) for typ,art in labels]
for name,(a,unused) in plots.items():
    for t in a.get_xticklabels()+a.get_yticklabels():
        if t.get_visible() and t.get_text():
            alltxt.append((name+' tick',t.get_text(),xybox(t)))
warn=[]
for i,(typ,txt,bb) in enumerate(alltxt):
    left,top,right,bottom=bb
    def fits(frame):
        x0,y0,x1,y1,lb=frame
        return left>=x0+.7 and top>=y0+.7 and right<=x1-.7 and bottom<=y1-.7
    if not any(fits(kf) for kf in frame_list):
        warn.append(('frame',typ,txt,bb.round(2).tolist()))
    for typ2,txt2,bb2 in alltxt[:i]:
        if min(right,bb2[2])-max(left,bb2[0])>.05 and min(bottom,bb2[3])-max(top,bb2[1])>.05:
            warn.append(('collision',typ,txt,typ2,txt2))
    if typ=='text':
        for name,(a,(x,y,wid,ht)) in plots.items():
            if min(x+wid,right)-max(x,left)>1. and min(y+ht,bottom)-max(y,top)>1. and not (name=='portfolio_histogram' and txt.startswith('Mean ')):
                warn.append(('axis',typ,txt,name))
print('Text labels',len(alltxt),'panels',len(plots),'overlap warnings',len(warn))
if warn:print(warn[:16])
info={'axes':{name:{'x':list(a.get_xlim()),'y':list(a.get_ylim()),'box':v} for name,(a,v) in plots.items()},
      'size_mm':[width_mm,height_mm],'text_count':len(alltxt),'warnings':warn,
      'histogram_count':int(ct.sum()),'dpi':dpi}
(BASE/'fig1-layout-check.json').write_text(json.dumps(info,indent=2),encoding='utf8')
fig.savefig(BASE/'fig1-review.png',dpi=320,facecolor='white')
fig.savefig(STEM.with_suffix('.pdf'),dpi=dpi,metadata={'Title':'Day-ahead storage trading under price feedback'})
fig.savefig(STEM.with_suffix('.svg'),dpi=dpi)
fig.savefig(STEM.with_suffix('.png'),dpi=dpi,facecolor='white')
fig.savefig(STEM.with_suffix('.tiff'),dpi=dpi,facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
plt.close(fig)
