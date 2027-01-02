"""Portable score tables and diagnostics used by the refreshed notebooks."""
from earnings_nl.analysis import *
def export():
    d,x,o=read()
    q=x[x.clock=='Call']
    a=horizons(q)
    a.index.name='hours_before'
    a.to_csv(P/'precall.csv')
    b=horizons(pd.read_csv(P/'same_horizon.csv'))
    b.index.name='hours_before'
    b.to_csv(P/'weekly_calibration.csv')
    orders=buys(o[(o.clock=='Call')&~o.one])
    orders.to_csv(P/'scheduled_trades.csv',index_label='model')
    print(a[['calls','contracts','Price','Fresh','Blend','gain','low','high','pooled','same horizon']].round(5).to_string())
    print(b[['calls','contracts','gain','low','high']].round(3).to_string())
    print(orders.loc[['Price','Segment','Fresh','Blend','FreshV2'],['calls','orders','YES','NO','realized','slip','delayed','per_buy_low','per_buy_high']].round(3).to_string())
    g=q[q.h==168]
    print('Seven day contrasts')
    for label,w in [('All',g),('Current',g[g.current]),('Through November',g[g.scheduled.str[:7]<='2026-11'])]:
        print(label,gain(w,'Fresh'),gain(w,'Fresh','Segment'))
if __name__=='__main__':export()
