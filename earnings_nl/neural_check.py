"""Audit published forecasts from saved horizon coefficients and frozen inputs."""
from earnings_nl.neural_replay import *
from earnings_nl.collect import EB
from scipy.special import expit,logit
def verify_results():
    for manifest,base in [('manifest.json',ROOT.parent),('nn_manifest.json',ROOT)]:
        for file,key in json.loads((P/manifest).read_text()).items():
            assert hashlib.sha256((base/file).read_bytes()).hexdigest()==key,file
    d=load_data()
    test=pd.read_csv(P/'neural_test.csv',keep_default_na=False,na_values=[''])
    assert not test.duplicated(['ticker','h']).any()
    assert set(test.h)==set(H)
    q=d[d.time>=GATE].set_index(['ticker','h']).sort_index()
    te=test.set_index(['ticker','h']).sort_index()
    assert q.index.equals(te.index)
    assert pd.to_datetime(te.time,utc=True,format='mixed').min()>=GATE
    assert pd.to_datetime(te.train_end,utc=True,format='mixed').max()<GATE
    assert (q.y==te.y).all()
    coefficients=pd.read_csv(P/'neural_coefficients.csv')
    for r in coefficients.to_dict('records'):
        fields=['Market']+RECIPES[r['model']]
        rows=q.index.get_level_values(1)==r['h']
        expected=expit(r['intercept']+logit(q.loc[rows,fields].clip(.01,.99).values)@np.array([r[k] for k in fields]))
        np.testing.assert_allclose(te.loc[rows,r['model']],expected,rtol=0,atol=1e-12)
    features=pd.read_csv(P/'neural_inputs.csv',keep_default_na=False)
    assert features.season_30d.eq(0).all()
    assert features.count_threshold.eq(0).all()
    assert features.doc1.ne('').equals(features.history_len.gt(0))
    assert features.doc2.ne('').equals(features.history_len.ge(.25))
    metadata=pd.read_csv(P/'new_calls.csv',keep_default_na=False)
    metadata=metadata[metadata.vintage.eq('Earnings25+Rogersurf')]
    old=pd.read_csv(EB/'calls.csv',keep_default_na=False)
    history=pd.concat([old,metadata],ignore_index=True).sort_values(['symbol','day'])
    event_times=d.groupby('group').opened.min()
    for symbol,part in features.groupby('symbol'):
        past=history[history.symbol.eq(symbol)].tail(8)
        docs=past.digest.tolist()[::-1]+['','']
        assert part.doc1.eq(docs[0]).all() and part.doc2.eq(docs[1]).all()
        assert part.history_len.eq(len(past)/8).all()
        for cutoff in past.available.dropna().unique():
            assert pd.Timestamp(cutoff)<event_times[symbol]
    orders=pd.read_csv(P/'neural_orders.csv')
    assert not orders.duplicated(['model','ticker']).any()
    joined=orders.merge(test[['ticker','h','current','scheduled','time']],on=['ticker','h','time'],validate='m:1',how='left')
    assert joined.current.eq(True).all()
    assert (pd.to_datetime(joined.scheduled,utc=True,format='mixed')>=GATE+pd.Timedelta(days=7)).all()
    assert (orders.edge>=5).all()
    print('Verified',len(te),'out-of-sample rows,',len(coefficients),'calibrators,',len(orders),'model-specific orders')
if __name__=='__main__':verify_results()
