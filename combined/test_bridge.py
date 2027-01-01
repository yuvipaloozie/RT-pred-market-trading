"""Regression checks for the completed quote vintage and retrospective screen."""
import unittest
from combined.bridge import inventory, matched, paired_stats, price_match, selection, common_deadline, random_five, np
from combined.pipeline import load

class EarningsAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=inventory()
        cls.results,cls.calls=matched(cls.r,load('quotes'))

    def test_coverage(self):
        d=load('downloads')
        u=load('universe')
        planned=u[u.planned & u.domain.eq('Earnings')]
        self.assertEqual(len(d),2332)
        self.assertEqual(set(planned.ticker),set(d.ticker))
        self.assertTrue(planned.sampled.all())
        self.assertEqual(d.event.nunique(),583)

    def test_old_screen(self):
        self.assertEqual(price_match(self.r),dict(bid=101,ask=101,net=101))
        picks,draws=selection(self.r)
        self.assertEqual(len(picks),21)
        self.assertLess(100*picks.chosen.mean(),draws.min())
        self.assertAlmostEqual(self.results.iloc[0].net,25.188095,places=5)

    def test_costs(self):
        t=self.results
        np.testing.assert_allclose(t.gap-t.half-t.slippage-t.fee,t.net,atol=1e-7)
        self.assertEqual(list(t.phrases.iloc[:4]),[101,104,302,313])
        self.assertEqual(t.iloc[4].phrases,t.iloc[5].phrases)
        self.assertEqual(t.iloc[4].calls,t.iloc[5].calls)
        self.assertAlmostEqual(t.iloc[4].actual,t.iloc[5].actual)
        self.assertAlmostEqual(t.iloc[1].net-t.iloc[2].net,self.calls.sorting_delta.mean())
        self.assertEqual(paired_stats(self.r,self.calls).loc['sorting_delta','weeks'],8)

    def test_placebos(self):
        np.testing.assert_allclose(common_deadline(self.r).net,self.results.net.iloc[1:3])
        self.assertLess(random_five(self.r).max(),self.results.net.iloc[1])

if __name__=='__main__':
    unittest.main()
