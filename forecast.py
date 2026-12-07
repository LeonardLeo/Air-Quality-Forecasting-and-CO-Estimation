"""Leakage-aware historical carbon monoxide estimation and forecasting."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent
TARGET = 'CO(GT)'
SENSORS = ['PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T(C)', 'RH', 'AH']
HORIZONS = (0, 1, 6, 24)


def source_path():
    for path in (ROOT/'Predicting CO Concentration/AirQuality.csv', ROOT/'data/AirQuality.csv'):
        if path.is_file(): return path
    raise FileNotFoundError('Supply the original CSV with --data or extract this package into the original repository.')


def load_data(path):
    raw = pd.read_csv(path)
    required = ['Date', 'Time', TARGET, *SENSORS]
    if not set(required).issubset(raw): raise ValueError('Missing required columns')
    raw = raw[required].copy()
    blank = raw.isna().all(axis=1)
    raw = raw.loc[~blank].copy()
    times = pd.to_datetime(raw.Date.astype(str)+' '+raw.Time.astype(str).str.replace('.', ':', regex=False), format='%d/%m/%Y %H:%M:%S', errors='raise')
    frame = raw[[TARGET, *SENSORS]].apply(pd.to_numeric, errors='raise').replace(-200, np.nan)
    if np.isinf(frame.to_numpy()).any(): raise ValueError('Infinite measurements')
    frame.index = pd.DatetimeIndex(times, name='timestamp')
    if frame.index.has_duplicates: raise ValueError('Duplicate hour in source')
    if frame[TARGET].lt(0).any(): raise ValueError('Negative measured CO')
    frame = frame.sort_index()
    if not len(frame) or not (frame.index == frame.index.floor('h')).all(): raise ValueError('Expected nonempty hourly timestamps')
    info = {'source_rows': len(raw), 'blank_rows_removed': int(blank.sum()), 'start': str(frame.index.min()), 'end': str(frame.index.max()), 'missing_source': {c:int(frame[c].isna().sum()) for c in frame}}
    frame = frame.asfreq('h')
    info.update(hour_grid_rows=len(frame), inserted_missing_hours=len(frame)-len(raw))
    return frame, info


def features(frame, horizon):
    if horizon not in HORIZONS: raise ValueError('Unsupported horizon')
    blocks=[frame[SENSORS].copy()]
    for lag in (1,3,24): blocks.append(frame[SENSORS].shift(lag).add_suffix(f'_lag{lag}'))
    blocks.append(frame[SENSORS].rolling(6,min_periods=3).mean().add_suffix('_mean6'))
    X=pd.concat(blocks,axis=1)
    hour,weekday=frame.index.hour.to_numpy(),frame.index.dayofweek.to_numpy()
    X['hour_sin']=np.sin(2*np.pi*hour/24); X['hour_cos']=np.cos(2*np.pi*hour/24)
    X['week_sin']=np.sin(2*np.pi*weekday/7); X['week_cos']=np.cos(2*np.pi*weekday/7)
    return X,frame[TARGET].shift(-horizon)


def partitions(index,horizon):
    a,b=index[int(len(index)*.7)],index[int(len(index)*.85)]
    t=index+pd.Timedelta(hours=horizon)
    return (t<a,(index>=a)&(t<b),index>=b),(a,b)


def models():
    return {'median':DummyRegressor(strategy='median'), 'ridge':make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=10)), 'hist_gradient_boosting':HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,l2_regularization=1,random_state=42)}


def metrics(y,p):
    return {'n':len(y),'mae':float(mean_absolute_error(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p)) if len(y)>1 else None}


def evaluate(frame,horizon):
    X,y=features(frame,horizon)
    masks,cuts=partitions(frame.index,horizon)
    usable=frame[SENSORS].notna().any(axis=1)&y.notna()
    tr,va,te=[m&usable for m in masks]
    if min(map(np.sum,(tr,va,te)))<10: raise ValueError('Too few labelled rows')
    vals={}
    for name,m in models().items():
        m.fit(X.loc[tr],y.loc[tr]); vals[name]=metrics(y.loc[va],m.predict(X.loc[va]))
    selected=min(vals,key=lambda k:vals[k]['mae'])
    fitted=models()[selected].fit(X.loc[tr|va],y.loc[tr|va])
    pred=pd.Series(fitted.predict(X.loc[te]),index=X.index[te])
    median=models()['median'].fit(X.loc[tr|va],y.loc[tr|va])
    report={'validation':vals,'selected':selected,'test':metrics(y.loc[te],pred),'test_median':metrics(y.loc[te],median.predict(X.loc[te])), 'train_rows':int(tr.sum()),'validation_rows':int(va.sum()),'test_start':str(cuts[1])}
    if horizon:
        common=te&frame[TARGET].notna()
        if common.any(): report['persistence_comparison']={'persistence':metrics(y.loc[common],frame.loc[common,TARGET]),'sensor_model':metrics(y.loc[common],pred.reindex(X.index[common]))}
    out=pd.DataFrame({'issue_time':pred.index,'target_time':pred.index+pd.Timedelta(hours=horizon),'observed':y.loc[te].to_numpy(),'predicted':pred.to_numpy()})
    return report,out


def run(path,out):
    frame,info=load_data(path); out.mkdir(parents=True,exist_ok=True)
    report={'data':info,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'horizons':{}}
    fig,axes=plt.subplots(4,1,figsize=(11,8.6),sharex=True)
    fig.subplots_adjust(left=.12,right=.96,top=.82,bottom=.10,hspace=.30)
    fig.text(.065,.96,'HISTORICAL TEST PERIOD',fontsize=10,weight='bold',color='#58626b')
    fig.text(.065,.91,'The first seven test days',fontsize=25,weight='bold',color='#262c30')
    fig.text(.065,.865,'Observed reference CO and sensor-model predictions by target timestamp.',fontsize=11,color='#58626b')
    start=frame.index[int(len(frame)*.85)].normalize()
    grid=pd.date_range(start,periods=168,freq='h')
    limits=[]
    for ax,h in zip(axes.flat,HORIZONS):
        result,pred=evaluate(frame,h); report['horizons'][str(h)]=result
        pred.to_csv(out/f'predictions_{h}h.csv',index=False)
        sub=pred.set_index('target_time').reindex(grid)
        limits.extend(sub[['observed','predicted']].stack().tolist())
        ax.plot(sub.index,sub.observed,label='Reference CO',color='#262c30',linewidth=1.15)
        ax.plot(sub.index,sub.predicted,label='Sensor model',color='#17659a',linewidth=1.35,linestyle='--')
        ax.set_title('Same-hour estimation' if h==0 else f'{h}-hour forecast',loc='left',fontsize=11,weight='bold')
        ax.set_ylabel('mg/m³',fontsize=9)
        ax.grid(color='#e3e7e9',linewidth=.6);ax.set_axisbelow(True)
        for spine in ('top','right','left'):ax.spines[spine].set_visible(False)
        ax.tick_params(axis='both',length=0,labelsize=9)
    lo=min(0,float(np.floor(min(limits))));hi=max(1,float(np.ceil(max(limits))))
    for ax in axes:ax.set_ylim(lo,hi);ax.set_xlim(grid[0],grid[-1])
    axes[-1].xaxis.set_major_locator(mdates.DayLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.96,.847),ncol=2,frameon=False,fontsize=9)
    fig.text(.065,.035,'Missing eligible target hours remain gaps. All four plots share the same time and concentration scales.',fontsize=9,color='#58626b')
    fig.savefig(out/'forecast_examples.png',dpi=160); plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path); p.add_argument('--output',type=Path,default=ROOT/'results'); a=p.parse_args()
    print(json.dumps(run(a.data or source_path(),a.output),indent=2,allow_nan=False))
