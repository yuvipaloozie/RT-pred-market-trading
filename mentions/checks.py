import pandas as pd
import numpy as np
from study import OUT, FOCUS

def diagnostics(x):
    q = x[(x.h==1)&(x.reason=='Quoted')].copy()
    assert (q.decision < pd.to_datetime(q.close_time,utc=True,format='mixed').astype('datetime64[ns, UTC]').astype('int64')/1e9).all()
    q['quoted'] = 1
    q['joint'] = q.YES1.notna() & q.NO1.notna()
    q['residual'] = q.yes-q.mid/100
    pairs = []
    for (name,unit),g in q.groupby(['cohort','broadcast']):
        z = g.residual.to_numpy()
        y = g.yes.to_numpy()
        if len(g)>1:
            pairs.append(dict(cohort=name,unit=unit,
                agreement=1-2*y.sum()*(len(y)-y.sum())/(len(y)*(len(y)-1)),
                cross=(z.sum()**2-z@z)/(len(z)*(len(z)-1)),
                square=np.mean(z*z)))
    p = pd.DataFrame(pairs).groupby('cohort').agg(events=('unit','size'),agreement=('agreement','mean'),
            cross=('cross','mean'),square=('square','mean'))
    p['co_error'] = p.cross/p.square
    p.to_csv(OUT/'dependence.csv')
    results = []
    for name,g in q.groupby('cohort'):
        common = g.dropna(subset=['NO0','NO1','NO3','YES1'])
        for label,f in [('Matched',common),('Spread ≤ 10¢',common[common.spread.round(5)<=10]),
                        ('Volume > 0',common[common.flow>0]),('20–80¢',common[common.mid.between(20,80)])]:
            a = f.groupby('broadcast')[['gap','spread','NO0','NO1','NO3','YES1']].mean()
            results.append(dict(cohort=name,filter=label,events=len(a),quotes=len(f),**a.mean()))
    stress = pd.DataFrame(results)
    stress.to_csv(OUT/'stress.csv',index=False)
    trades = pd.read_csv(OUT/'prints.csv').merge(x[x.h==1][['ticker','flow','reason']],on='ticker')
    trades.to_csv(OUT/'trade_check.csv',index=False)
    return p[['events','agreement','co_error']],stress,trades

