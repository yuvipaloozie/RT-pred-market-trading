"""Deterministic unit checks and audit against the frozen input cache."""
import unittest
import pandas as pd
import numpy as np
import json,hashlib
from combined.data import quote,P,ROOT
from combined.language import pattern,PUBLISHED
from combined.model import CORE,EXT,history_features,fit_predict
from combined.pipeline import inputs
from combined.trading import settle,orders,fees,book,balance,interval

class Mechanics(unittest.TestCase):
    def test_bar_schemas(self):
        t=pd.Timestamp('2025-09-07T20:00Z')
        for suffix,key in [('_dollars','volume_fp'),('','volume')]:
            bar={'yes_bid':{'close'+suffix:'.40'},'yes_ask':{'close'+suffix:'.50'},key:'1'}
            cache={int(t.timestamp()):bar}
            self.assertEqual(quote(cache,t,t+pd.Timedelta('1h'))['mid'],45)
            self.assertEqual(quote(cache,t,t)['reason'],'Closed')
            self.assertEqual(quote(cache,t-pd.Timedelta('1h'),t)['reason'],'Missing bar')
            bar['yes_ask']['close'+suffix]='.38'
            self.assertEqual(quote(cache,t,t+pd.Timedelta('1h'))['reason'],'Invalid book')
    def test_language(self):
        r=pattern('earn / margin')
        for s in ['earned','pre-earn','unearned','marginal']:self.assertFalse(r.search(s))
        for s in ['earn','Margins',"margin’s"]:self.assertTrue(r.search(s))
    def test_decisions(self):
        x=pd.DataFrame(dict(ticker=list('abcd'),event=list('1223'),time=[1,1,2,1],bid=44.,ask=50.,
                            Joint=[.59,.33,.93,.43],y=[1,0,0,1],next_ask=[53,51,50,50],next_bid=[41,44,48,39]))
        t=settle(x)
        self.assertEqual(t.ticker.tolist(),['b','a'])
        self.assertEqual(t.side.tolist(),['NO','YES'])
        np.testing.assert_allclose(t.net,[41,47])
        self.assertEqual(settle(x,delay=True,slip=0).filled.sum(),1)
        np.testing.assert_allclose(fees(np.array([1,50,99])),[1,2,1])
        pd.testing.assert_frame_equal(orders(x),orders(x.assign(y=1-x.y,next_ask=2,next_bid=1)))
    def test_future_targets(self):
        t=pd.Timestamp('2026-01-01T00:00Z')
        x=pd.DataFrame(dict(event=list('abcd'),ticker=list('abcd'),domain='Earnings',
                  month=['2025-11','2025-12','2026-01','2026-02'],group='A',term='term',words=1,multiple=0,
                  known=[t-pd.Timedelta('20D'),t,t+pd.Timedelta('2h'),t+pd.Timedelta('33D')],y=[1,0,0,1]))
        a=history_features(x)
        self.assertEqual(a.pair_n.iloc[2],1)
        x.loc[1:,'y']=1-x.loc[1:,'y']
        pd.testing.assert_frame_equal(a.iloc[:3],history_features(x).iloc[:3])
    def test_blocks(self):
        a=pd.DataFrame(dict(week=[1,2,3,4,5],net=[2]*5))
        self.assertEqual(interval(a),(2.,2.))

class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.x,cls.a,cls.g,cls.u=inputs()
    def test_manifest(self):
        n=json.loads((ROOT/'vintage.json').read_text())['limit']
        self.assertEqual(len(self.a),json.loads((ROOT/'vintage.json').read_text())['forecasts'])
        self.assertEqual(len(self.x),3*self.d.sampled.sum())
        self.assertEqual(self.x.duplicated(['h','ticker']).sum(),0)
        raw=pd.read_csv(P/'universe.csv')
        planned=raw[raw.domain.eq('Earnings')&raw.planned]
        ranks=planned.ticker.map(lambda t:hashlib.sha256((t+'order').encode()).digest())
        self.assertEqual(set(ranks.sort_values().index[:n]),set(planned[planned.sampled].index))
    def test_timestamps(self):
        z=self.a
        self.assertTrue((z.fit_through<z.asof_time).all())
        self.assertTrue((z.last_label<z.asof_time).all())
        self.assertTrue((z.asof_time<=z['first']).all())
        self.assertTrue((z.time==z.opened.dt.ceil('h')+pd.to_timedelta(z.h,unit='h')).all())
        self.assertTrue(((z.time<z.closed)&(z.time<z.first_result)).all())
        self.assertTrue((z.through.isna()|(z.through<z.opened-pd.Timedelta('2D'))).all())
        self.assertTrue((z.latest.isna()|(z.latest<z['first']-pd.Timedelta('14D'))).all())
        self.assertTrue((z.loc[z.public.eq(True),'first']>=PUBLISHED).all())
        self.assertTrue(z.groupby('event').late.nunique().max()==1)
    def test_scores(self):
        self.assertTrue(self.a[CORE].notna().all().all())
        f=self.g[self.g.domain=='Earnings']
        self.assertTrue(f[EXT].notna().all().all())
        for k in CORE+EXT:self.assertTrue(f[k].between(0,1,inclusive='neither').all())
        np.testing.assert_allclose(f.Market,(f.ask+f.bid)/200)
        self.assertFalse(self.a.duplicated(['ticker','h','frozen']).any())
    def test_label_blind(self):
        # Rebuild a complete late fold with all test labels flipped and all future fields replaced.
        base=self.x[self.x.h.eq(6)].merge(history_features(self.d).rename(columns={'asof':'asof_time'}),on='ticker')
        test=self.g[self.g.domain.eq('Earnings')&self.g.late]
        test=test[test.month.eq(test.month.min())]
        tr=base[base.mid.notna()&base.domain.eq('Earnings')&(base.known<test.asof_time.iloc[0])]
        changed=test.assign(y=1-test.y,settled=pd.NaT,known=pd.NaT,next_bid=0,next_ask=0)
        np.testing.assert_allclose(fit_predict(tr,changed,'Joint'),test.Joint,atol=1e-10)
        pd.testing.assert_frame_equal(orders(test),orders(changed))
    def test_ledger(self):
        for k in CORE[1:]:
            b=book(self.u,self.g,k)
            self.assertTrue(b.event.is_unique)
            self.assertEqual(b.filled.sum(),len(orders(self.g,k)))
            self.assertTrue((b.loc[b.filled,'ev']>=3).all())
            ledger=balance(b)
            self.assertAlmostEqual(ledger.risk.iloc[-1],0)
            self.assertAlmostEqual(ledger.equity.iloc[-1],100+b.net.sum()/100)

if __name__=='__main__':unittest.main()
