"""A veto may skip the selected NO order, never redirect it to a different strike."""
import unittest
import pandas as pd

from scripts.run_variants import compare


class TestVariants(unittest.TestCase):
    def setUp(self):
        self.frame=pd.DataFrame([
            dict(title='Test', ticker=str(k), event_id='e', movie_id='m', strike=k,
                 entry_ts=100, close_ts=190, label_ts=200, snapshot_ts=90, max_train_ts=70,
                 outcome_yes=1,mid_price=p+.01,yes_bid=p,yes_ask=p+.02,p_m2=.40,p_m3=.99)
            for k,p in [(50,.56),(55,.50)]])
        self.forecast=dict(model='cat60_ridge40',entry_ts=100,max_train_ts=80,
                           feature_cutoff_ts=100,p_yes={'50':.10,'55':.90})

    def run_case(self):
        return compare(self.frame,{'e':self.forecast},7)

    def test_veto_rejects_without_substitution(self):
        stats,books,_,_=self.run_case()
        self.assertEqual(books['A'][0]['ticker'],'55')
        self.assertEqual(books['B'][0]['side'],'NO')
        self.assertEqual(books['C'],[])
        self.assertEqual(books['D'],[])
        self.assertEqual(stats[2]['avoided_losses'],1)
        self.assertEqual(stats[2]['loss_saved'],51.75)

    def test_calibration_is_independent_of_film_model(self):
        self.frame['p_m2']=.50
        self.forecast['p_yes']['55']=.20
        _,books,_,_=self.run_case()
        self.assertEqual(books['A'],books['C'])
        self.assertEqual(books['B'],[])
        self.assertEqual(books['D'],[])

    def test_no_model_no_veto_and_no_outcome_in_decision(self):
        self.forecast['model']='cold_start'
        _,books,_,decisions=self.run_case()
        self.assertEqual(books['A'],books['C'])
        self.frame['outcome_yes']=0
        self.assertEqual(decisions,self.run_case()[3])

    def test_leakage_fails_loudly(self):
        self.forecast['max_train_ts']=100
        with self.assertRaises(ValueError):
            self.run_case()
