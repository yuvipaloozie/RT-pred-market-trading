"""Secondary descriptive checks. No subgroup search for a winning rule."""
import pandas as pd
import numpy as np
from study import inference, OUT

def compare(x):
    q = x[x.reason=='Quoted'].copy()
    q['passive_bound'] = q.gap # hypothetical midpoint, no fee, no queue
    q['half_fill'] = q.NO1*.5
    q['fee'] = q.gap-q.spread/2-1-q.NO1
    assert q.fee.dropna().round(6).isin([1,2]).all()
    q['prior'] = q.pre_schedule
    checks = []
    for (scope,h),g in q.groupby(['cohort','h']):
        for label,sub in [('Full',g),('Pilot',g[g.sampled]),('Schedule',g[g.prior]),
                          ('Narrow',g[g.spread.round(6)<=10]),
                          ('Traded',g[g.flow>0]),('Interior',g[(g.bid>1.001)&(g.ask<98.999)])]:
            sub = sub.dropna(subset=['NO1'])
            if sub.empty: continue
            a = sub.groupby('broadcast')[['gap','spread','fee','NO1','half_fill','passive_bound']].mean()
            checks.append(dict(cohort=scope,h=h,scenario=label,n=len(sub),**a.mean(),
                               **inference(sub,'NO1')))
    checks = pd.DataFrame(checks).drop(columns=['mean','p'])
    checks.to_csv(OUT/'comparisons.csv',index=False)
    rates = x.assign(quoted=x.reason.eq('Quoted'),fills=x.NO1.notna()).groupby(
        ['cohort','h','result']).agg(rows=('ticker','size'),quoted=('quoted','mean'),price_possible=('fills','mean'))
    rates.to_csv(OUT/'availability.csv')
    # Hold both the contract set and event weights fixed across observation times.
    paired = q.pivot(index=['cohort','broadcast','ticker'],columns='h',values='NO1')
    comparisons = []
    for h in (6,24):
        pair = paired[[1,h]].dropna().reset_index()
        pair['change'] = pair[h]-pair[1]
        for c,g in pair.groupby('cohort'):
            changes = g.groupby('broadcast').change.mean().to_numpy()
            rng = np.random.default_rng(20261228)
            lo,hi = np.quantile(rng.choice(changes,(10000,len(changes))).mean(1),[.025,.975]) if len(changes)>1 else (np.nan,np.nan)
            comparisons.append(dict(cohort=c,later=h,contracts=len(g),events=len(changes),
                  change=changes.mean(),lo=lo,hi=hi))
    timing = pd.DataFrame(comparisons)
    timing.to_csv(OUT/'paired.csv',index=False)
    return checks,rates,timing

