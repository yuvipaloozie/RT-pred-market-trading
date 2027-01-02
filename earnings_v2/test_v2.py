"""Offline QA. Run from project root after training."""
import unittest
from earnings_v2.model import *
from earnings_v2.corpus import matcher,count
from combined.trading import orders

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=market()
        cls.source=pd.read_csv(P/'transfer.csv')
        cls.listing=listings()
        cls.rev=edits()
        cls.z=features(cls.d,cls.source,cls.listing,cls.rev)
        cls.saved=pd.read_csv(P/'predictions.csv')
    def test_snapshot(self):
        for k,v in json.loads((P/'manifest.json').read_text()).items():
            self.assertEqual(hashlib.sha256((ROOT.parent/k).read_bytes()).hexdigest(),v,k)
        self.assertEqual(set(self.rev),set(MAP.values()))
        self.assertEqual(len(self.z),len(self.source))
        self.assertTrue((self.z.through<self.z['asof']).all())
        self.assertTrue((self.z.known>self.z.opened).all())
        self.assertTrue((self.z.last_label<self.z['asof']).all())
        self.assertFalse(self.z[ALL].isna().any().any())
    def test_matching(self):
        terms=['ai / artificial intelligence','cost','cloud']
        text="Chair costs, artificial intelligence. AI cloud-based cloud."
        np.testing.assert_array_equal(count(matcher(terms),text,3),[2,1,1])
        np.testing.assert_array_equal(count(matcher(terms+['cloud-based']),text,4)[:3],[2,1,1])
    def test_language(self):
        a=Archive()
        self.assertEqual(len(a.meta),33030)
        self.assertTrue(a.meta.digest.is_unique)
        self.assertTrue(a.meta.day.max()<'2025-06-01')
        terms=['cloud','debt','tariff','artificial intelligence']
        end=np.datetime64('2024-01-01')
        before=a.features('AAPL',terms,end)
        a.count[a.day>=end]=50
        a.broad.cache_clear()
        np.testing.assert_allclose(before,a.features('AAPL',terms,end))
    def test_future(self):
        cut=pd.Timestamp('2026-10-01',tz='UTC')
        other=self.d.copy()
        other.loc[other.known>=cut,'y']=1-other.loc[other.known>=cut,'y']
        l=self.listing[self.listing.opened<cut]
        r={k:v[v<cut] for k,v in self.rev.items()}
        alt=features(other,self.source,l,r)
        g=alt[alt['asof']==cut]
        before=self.z[self.z['asof']==cut]
        pd.testing.assert_frame_equal(before[ALL],g[ALL])
        pred=fold(alt[alt.known<cut],g)
        saved=self.saved[self.saved.month=='2026-10'].set_index('ticker').loc[pred.ticker]
        np.testing.assert_allclose(pred[RULES],saved[RULES],atol=1e-8)
        np.testing.assert_allclose(pred.V2,saved.Frozen,atol=1e-8)
    def test_gate(self):
        late=self.source.assign(published='2026-04-30T00:00:00Z')
        with self.assertRaises(AssertionError):
            features(self.d,late,self.listing,self.rev)
    def test_prices_and_orders(self):
        f=replay(self.z)
        self.assertTrue(f.ticker.is_unique)
        self.assertTrue((f.fit_through<f['asof']).all())
        self.assertTrue((f.n_train>=50).all())
        self.assertTrue(f.V2.between(0,1).all())
        self.assertTrue(set(['mid','bid','ask','volume','y','result','known','settled']).isdisjoint(ALL))
        np.testing.assert_allclose(f.V2,self.saved.V2,atol=1e-8)
        u,t=quote_sample(f)
        self.assertTrue(u.event.is_unique)
        a=orders(t,'V2')
        b=orders(t.assign(y=1-t.y,next_bid=0,next_ask=1,known=pd.NaT),'V2')
        pd.testing.assert_frame_equal(a,b)
        self.assertTrue(t[t.ticker.isin(a.ticker)].event.is_unique)
        self.assertTrue((a.ev>=3).all())
if __name__=='__main__':
    with threadpool_limits(limits=2):unittest.main()
