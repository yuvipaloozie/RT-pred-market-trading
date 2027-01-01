import unittest
import numpy as np
import pandas as pd
from study import snapshot, profit, classify, inference, schedule, sign_test

class Screen(unittest.TestCase):
    def test_exact(self):
        from itertools import product
        for v in ([1,-1],[1,2,4],[0,0,0],[2,-3,7,-5,1]):
            counts = [abs(np.dot(s,v))>=abs(sum(v)) for s in product((-1,1),repeat=len(v))]
            self.assertEqual(sign_test(np.array(v)),np.mean(counts))

    def test_boundary(self):
        bar = dict(end_period_ts=7200,yes_bid={'close':'.45'},yes_ask={'close':'.51'},volume='0')
        self.assertEqual(snapshot([bar],1,7201,1)['decision'],7200)
        self.assertEqual(snapshot([bar],1,7200,1)['reason'],'Closed')
        self.assertEqual(snapshot([bar],0,8000,1)['reason'],'No bar')
        self.assertEqual(snapshot([bar],1,20000,2)['reason'],'No bar')
        bar['yes_ask']['close']='.45'
        self.assertEqual(snapshot([bar],1,7201,1)['reason'],'No two-sided quote')

    def test_fees(self):
        self.assertEqual(profit(50,100,1),47)
        self.assertEqual(profit(2,0,1),-4)
        self.assertTrue(np.isnan(profit(99,100,1)))
        for y in (0,100):
            self.assertAlmostEqual(48-y-profit(55,100-y,1),3+1+2)

    def test_week(self):
        g = pd.DataFrame(dict(broadcast=['A','A','B','C'],week=[1,1,2,3],x=[0,2,2,3]))
        r = inference(g,'x')
        self.assertEqual(r['mean'],2)
        self.assertEqual(r['p'],.25)
        self.assertEqual(r['drop_best'],1.5)

    def test_scope(self):
        units = [classify(dict(event_ticker='KXSNLMENTION-26MAY'+day,
            title='Saturday Night Live '+scope,rules_primary=''))[1]
            for day,scope in [('02','monologue'),('03','Weekend Update')]]
        self.assertEqual(units[0],units[1])
        self.assertEqual(schedule('Love Island USA Season 8 Episode 11?'),
                         pd.Timestamp('2026-06-15T01:00Z').timestamp())
        self.assertEqual(schedule('Survivor Season 49 Finale'),pd.Timestamp('2025-12-17T05:00Z').timestamp())

if __name__=='__main__': unittest.main()
