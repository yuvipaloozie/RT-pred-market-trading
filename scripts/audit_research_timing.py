"""Offline audit, run from repository root. Never writes to research inputs or ledgers."""
from pathlib import Path
from datetime import datetime
import ast, json, math, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import duckdb
sys.path.insert(0, str(Path('src').resolve()))
from rt_quant.models import phase6 as model
D=Path('data')
P=D/'pit_store'
def table(k):
    return duckdb.read_parquet(str(P/(k+'.parquet'))).df()
def records(name):
    return [json.loads(l) for l in (D/name).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def stamp(t):
    return datetime.fromisoformat(t.replace('Z','+00:00')).timestamp()
def helpers(file,names):
    # Use the exact archived rules without executing notebook builders or their writes.
    s=Path('scripts',file+'.py').read_text(encoding='utf-8-sig')
    tree=ast.parse(s[s.index('def '+names[0]+'('):s.index('\n    return best\n',s.index('def pre_close_snapshot'))+17 if len(names)==1 else s.index('def fit_logistic_mle')].replace(chr(92)+'"','"'))
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    exec(compile(tree,file,'exec'),globals())
helpers('build_phase0_5_screener',['pre_close_snapshot'])
helpers('build_phase0_5b_deep_audit',['candle_price_spread','candle_at_horizon','anchor_candle'])
ANCHOR_HRS={'Earnings Mentions':72,'Media/Speech Mentions':6,'Awards (Oscars/Emmys)':168}
original=records('kalshi_rt_candles.jsonl')
other=records('phase0_5_verticals.jsonl')
markets={m['ticker']:m for m in json.loads((D/'kalshi_rt_markets.json').read_bytes()) if m.get('result') in ('yes','no')}
labels={}
for m in markets.values():
    if m.get('settlement_ts'):
        e=m['event_ticker']
        labels[e]=max(labels.get(e,0),math.ceil(stamp(m['settlement_ts'])))
def screens():
    rows=defaultdict(Counter)
    for r in other+original:
        if r.get('result') not in ('yes','no'):continue
        v=r.get('vertical','RT')
        a=rows[v]
        a['raw']+=1
        close,opened=stamp(r['close_time']),stamp(r['open_time'])
        cs=sorted(r['candles'] or [],key=lambda c:c['ts'])
        snap=pre_close_snapshot(cs,opened,close)
        if snap:
            life=max(3600,close-opened)
            target=close-(604800 if life>=864000 else max(21600,int(.5*life)))
            a['screen']+=1
            a['late1']+=int(snap['ts']>target)
        if v in ANCHOR_HRS:
            b=anchor_candle(cs,close,v)
            if b and .01<=candle_price_spread(b)[0]<=.99:
                a['anchor']+=1
                a['late2']+=int(b['ts']>close-3600*ANCHOR_HRS[v])
    print('Archived screens only',dict(rows))
    raw=set(markets)
    first={r['ticker'] for r in original}
    complete={r['ticker'] for r in model._candles(D)}
    print('resolved, original coverage, combined coverage, unmatched',len(raw),len(raw&first),len(raw&complete),len(complete-raw))
    assert raw==complete, 'Reassess missing RT histories before relying on replay'
    print('raw differing close vs expected',sum(m.get('expected_expiration_time')!=m['close_time'] for m in markets.values()))
    counts=defaultdict(set)
    for m in markets.values():counts[m['event_ticker']].add(m['close_time'])
    print('multiple final closes', [k for k,t in counts.items() if len(t)>1])
def legacy():
    s=table('market_snapshots')
    print('old snapshots, future, stale',len(s),sum(s.snapshot_ts>s.close_ts-s.horizon_days*86400),sum(s.snapshot_ts<s.close_ts-(s.horizon_days+1)*86400))
    movies=table('movies').dropna(subset=['final_rt_score'])
    movies['known']=movies.movie_id.str.replace('kalshi:','',regex=False).map(labels)
    evals=table('oos_movies').sort_values(['release_date','movie_id']).reset_index(drop=True)
    zoo=duckdb.read_parquet(str(D/'phase2b/sprint3_zoo_oos.parquet')).df()
    print('same forecast universe',set(zoo.movie_id)==set(evals.movie_id),len(zoo),len(evals))
    pv=table('pageviews')
    views=set(zip(pv.movie_id,pv.view_date.astype(str)))
    for h in (14,10,7,5):
        raw=s[(s.horizon_days==h)&s.movie_id.isin(evals.movie_id)&s.actual_score.notna()]
        g=raw.groupby('movie_id').agg(close=('close_ts','min'))
        past=[]
        tally=Counter()
        for i,r in evals.iterrows():
            if r.movie_id not in g.index:continue
            e=r.event_id
            entry=g.loc[r.movie_id,'close']-86400*h
            train=movies[movies.release_date<evals.iloc[i-i%6].release_date]
            tally['movies']+=1
            tally['cached_fit_unsettled']+=int((train.known>=entry).any())
            tally['release_history_unsettled']+=int(((movies.release_date<r.release_date)&(movies.known>=entry)).any())
            tally['entry_date_view']+=int((r.movie_id,str(pd.Timestamp(entry,unit='s').date())) in views)
            if len(past)>=25 and len(set(y for _,_,y in past))==2:
                tally['calibrated']+=1
                tally['unsettled_calibration']+=int(any(label>=entry for _,label,_ in past))
            eligible=[(label,y) for close,label,y in past if close<entry]
            if len(eligible)>=25 and len(set(y for _,y in eligible))==2:
                tally['close_gate_unsettled']+=int(any(label>=entry for label,y in eligible))
            past.extend((g.loc[r.movie_id,'close'],labels[e],y) for y in raw[raw.movie_id==r.movie_id].outcome_yes)
        print(h,tally)
    for k,h in [('kelly_trades_taker',7),('s3_t14_trades',14)]:
        trades=table(k)
        print(k,len(trades),'entries before a prior row settled',sum(any(labels[e]>=r.close_ts-h*86400 for e in trades.event_id.iloc[:i]) for i,r in enumerate(trades.itertuples())))
def retime():
    """Isolate the settlement filter in archived RT-02, holding legacy inputs fixed."""
    old=table('oos_contracts')
    X=[];Y=[];T=[];delta=[];unsettled=set();fitted=set()
    for r in table('oos_movies').sort_values(['release_date','movie_id']).itertuples():
        g=old[old.movie_id==r.movie_id]
        design=[[model.logit(row.mid_price),(r.ens_prior_mean-r.mkt_implied_mean)/25,r.hype_base_divergence,row.pre_drift_14_7] for row in g.itertuples()]
        def predict(mask):
            y=np.asarray(Y)[mask]
            b=np.array([0.,1.,0.,0.,0.])
            if len(y)>=25 and len(set(y))==2:
                b=model.fit_market_anchored_logit(np.asarray(X)[mask],y,lam_feats=14.)
                b[1]=np.clip(b[1],.85,1.90)
            return np.clip([model.sigmoid(b[0]+np.dot(x,b[1:])) for x in design],.005,.995)
        pred=predict(np.ones(len(Y),bool))
        np.testing.assert_allclose(pred,g.p_regime_a,atol=1e-7)
        for j,row in enumerate(g.itertuples()):
            valid=np.asarray(T)<row.close_ts-604800
            if len(Y)>=25 and len(set(Y))==2:
                fitted.add(row.event_id)
                if not valid.all():unsettled.add(row.event_id)
            clean=predict(valid)
            delta.append((row.event_id,abs(clean[j]-pred[j])))
        X.extend(design);Y.extend(g.outcome_yes);T.extend([labels[r.event_id]]*len(g))
    print('T-7 calibrated films with any unavailable labels',len(unsettled),'of',len(fitted))
    d=pd.DataFrame(delta,columns=['event','change'])
    print('archived calibration changed contracts, movies, mean and max pp',sum(d.change>1e-7),d[d.change>1e-7].event.nunique(),100*d.change.mean(),100*d.change.max())
def stress(frame):
    from rt_quant.backtest.phase6 import replay
    flagged={m['event_ticker'] for m in markets.values() if m['close_time']!=m.get('expected_expiration_time')}
    base=frame[frame.ticker.isin({r['ticker'] for r in original})]
    for name,z,pure in [('original',frame,True),('before_backfill',base,True),('drop_clock_disagreement',frame[~frame.event_id.isin(flagged)],True),('no_festival_filter',frame,False)]:
        t=model.walk(z,7,pure)
        print(name,len(t),t.event_id.nunique())
        for k in ['NO','M2','M3']:
            stats,trades=replay(list(t.itertuples()),k)
            print(k,len(trades),round(stats['return_pct'],3))
            for cut in t.entry_ts.quantile([.25,.5,.75],interpolation='higher'):
                alt=t[t.entry_ts<=cut].copy()
                mask=alt.label_ts>=cut
                alt.loc[mask,'outcome_yes']=1-alt.loc[mask,'outcome_yes']
                _,changed=replay(list(alt.itertuples()),k)
                def orders(ts):
                    return sorted((r['event_id'],r['entry_ts'],r['side'],r['strike'],r['qty'],r['stake']) for r in ts if r['entry_ts']<=cut)
                assert orders(changed)==orders(trades)
def validation():
    frame=model.load_quotes(P)
    # Compare to venue inventory before any historical trade selection.
    assert frame.ticker.isin(markets).all()
    for h in model.HORIZONS:
        for pure in (False,True):
            name=f"phase6_{h}_"+('pure' if pure else 'all')
            saved=table(name).sort_values('ticker').reset_index(drop=True)
            fresh=model.walk(frame,h,pure).sort_values('ticker').reset_index(drop=True)
            pd.testing.assert_frame_equal(saved,fresh,check_dtype=False,atol=1e-9)
            assert saved.ticker.is_unique
            assert (saved.label_ts==saved.event_id.map(labels)).all()
            assert (saved.max_train_ts<saved.entry_ts).all()
            assert (saved.entry_ts<saved.label_ts).all()
            assert (saved.entry_ts-saved.snapshot_ts).between(0,86400).all()
            assert (saved.ticker.map(lambda t:stamp(markets[t]['open_time']))<=saved.snapshot_ts).all()
            # At three cutoffs, change every unsettled label, holding the observable book fixed.
            for cut in saved.entry_ts.quantile([.25,.5,.75],interpolation='higher'):
                alt=frame[frame.entry_ts<=cut].copy()
                mask=alt.label_ts>=cut
                alt.loc[mask,'actual_score']=100-alt.loc[mask,'actual_score']
                alt.loc[mask,'outcome_yes']=1-alt.loc[mask,'outcome_yes']
                z=model.walk(alt,h,pure).sort_values('ticker')
                cols=['p_m2','p_m3','forecast_mean']
                pd.testing.assert_frame_equal(z.set_index('ticker')[cols],saved[saved.entry_ts<=cut].set_index('ticker')[cols])
            bad=saved.ticker.map(lambda t:markets[t]['close_time']!=markets[t].get('expected_expiration_time'))
            print(name,len(saved),saved.event_id.nunique(),'clock mismatches',bad.sum(),'age median hours',round((saved.entry_ts-saved.snapshot_ts).median()/3600,2))
    # Verify recording a later bar would not affect an earlier scan.
    from unittest.mock import patch
    from copy import deepcopy
    rec=list(model._candles(D))
    for cut in frame.entry_ts.quantile([.25,.5,.75],interpolation='higher'):
        changed=deepcopy(rec)
        for r in changed:
            r['volume']=1e10
            for c in r['candles']:
                if c['ts']>cut:
                    c.update(bid=.01,ask=.02,vol=1e10)
        with patch.object(model,'_candles',return_value=iter(changed)):
            other_frame=model.load_quotes(P)
        def prefix(t):
            return t[t.entry_ts<=cut].sort_values(['ticker','entry_ts']).reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix(frame),prefix(other_frame))
    for name in ['dynamic_pure','overlay_forecasts','early_predictions']:
        t=table(name)
        print(name,len(t))
        assert (t.entry_ts<t.label_ts).all()
        for k in ['max_train_ts','film_train_ts','s3_train_ts','last_label']:
            if k in t:assert (t[k]<t.entry_ts).all(),k
        for k in ['snapshot_ts','opened','production_ts','wiki_ts']:
            if k in t:assert (t[k]<=t.entry_ts).all(),k
        if 'snapshot_ts' in t:assert (t.entry_ts-t.snapshot_ts).between(0,86400).all()
if __name__=='__main__':
    screens()
    legacy()
    retime()
    stress(model.load_quotes(P))
    validation()
