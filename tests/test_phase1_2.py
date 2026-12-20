"""Unit tests for Phase 1 & Phase 2 PIT store, EB features, Regime A prior, Regime B updater, and Kelly backtest."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pylibs"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from rt_quant.backtest import (
    binary_kelly_fraction,
    brier_score,
    movie_clustered_bss,
    run_fractional_kelly_backtest,
)
from rt_quant.features import build_pit_features
from rt_quant.ingestion import (
    classify_release_window,
    detect_sequel_or_franchise,
    generate_empirical_review_trajectory,
    normalize_movie_title,
)
from rt_quant.models import (
    BetaScoreDist,
    CatBoostDistributionalPrior,
    EnsembleDistributionalPrior,
    ExtraTreesDistributionalPrior,
    HierarchicalEBBetaPrior,
    HistGBDTDistributionalPrior,
    LightGBMDistributionalPrior,
    MLPDistributionalPrior,
    QuantileGBDTDistributionalPrior,
    RegimeADistributionalPrior,
    RegimeBBayesianUpdater,
    XGBoostDistributionalPrior,
    beta_from_mean_std,
    combine_beta_mixture,
    fit_market_anchored_logit,
    market_ladder_crps,
    market_ladder_to_beta,
)
from rt_quant.store import PITStore


class TestPITStoreAndFeatures(unittest.TestCase):
    def test_pit_store_enforces_temporal_barriers(self):
        with tempfile.TemporaryDirectory() as tmp:
            with PITStore(tmp) as store:
                movies = pd.DataFrame(
                    [
                        {"movie_id": "m1", "title": "A", "release_date": "2023-05-01", "final_rt_score": 80.0},
                        {"movie_id": "m2", "title": "B", "release_date": "2024-05-01", "final_rt_score": 60.0},
                        {"movie_id": "m3", "title": "C", "release_date": "2025-05-01", "final_rt_score": 90.0},
                    ]
                )
                pvs = pd.DataFrame(
                    [
                        {"movie_id": "m2", "article": "B", "view_date": "2024-04-20", "views": 500},
                        {"movie_id": "m2", "article": "B", "view_date": "2024-04-25", "views": 900},
                    ]
                )
                revs = pd.DataFrame(
                    [
                        {"movie_id": "m2", "review_idx": 1, "review_ts": 1000, "is_fresh": 1, "is_top_critic": 0},
                        {"movie_id": "m2", "review_idx": 2, "review_ts": 2000, "is_fresh": 0, "is_top_critic": 1},
                    ]
                )
                snaps = pd.DataFrame(
                    [
                        {"venue": "kalshi", "event_id": "E1", "movie_id": "m2", "strike": 60.0,
                         "horizon_days": 7, "snapshot_ts": 100, "close_ts": 200, "mid_price": 0.55},
                    ]
                )
                store.write_table("movies", movies)
                store.write_table("pageviews", pvs)
                store.write_table("critic_reviews", revs)
                store.write_table("market_snapshots", snaps)

                hist = store.query_historical_movies("2024-05-01")
                self.assertEqual(hist["movie_id"].tolist(), ["m1"])

                pv_sub = store.query_pre_release_pageviews("m2", "2024-04-22")
                self.assertEqual(len(pv_sub), 1)
                self.assertEqual(int(pv_sub.iloc[0]["views"]), 500)

                rev_sub = store.query_reviews_as_of("m2", as_of_ts=1500)
                self.assertEqual(len(rev_sub), 1)

                checks = store.assert_no_lookahead()
                self.assertTrue(all(checks.values()))

    def test_eb_features_strictly_chronological_zero_lookahead(self):
        base = pd.DataFrame(
            [
                {"movie_id": "m1", "title": "F1", "release_date": "2022-01-10", "director": "DirA",
                 "studio": "A24", "primary_genre": "Drama", "release_window": "dump_window",
                 "is_sequel": 0, "is_franchise": 0, "runtime_min": 110, "final_rt_score": 90.0},
                {"movie_id": "m2", "title": "F2", "release_date": "2023-01-10", "director": "DirA",
                 "studio": "A24", "primary_genre": "Drama", "release_window": "dump_window",
                 "is_sequel": 0, "is_franchise": 0, "runtime_min": 110, "final_rt_score": 85.0},
                {"movie_id": "m3", "title": "F3", "release_date": "2023-01-10", "director": "DirA",
                 "studio": "A24", "primary_genre": "Drama", "release_window": "dump_window",
                 "is_sequel": 0, "is_franchise": 0, "runtime_min": 110, "final_rt_score": 20.0},
            ]
        )
        mutated = base.copy()
        mutated.loc[mutated["movie_id"] == "m3", "final_rt_score"] = 99.0

        f1 = build_pit_features(base)
        f2 = build_pit_features(mutated)
        # Mutating m3 (2023-01-10) must NOT change m1 (2022) OR same-day m2 (2023-01-10)
        for mid in ("m1", "m2"):
            r1 = f1[f1["movie_id"] == mid].iloc[0]
            r2 = f2[f2["movie_id"] == mid].iloc[0]
            self.assertAlmostEqual(r1["director_eb_score"], r2["director_eb_score"], places=8)
            self.assertAlmostEqual(r1["studio_eb_score"], r2["studio_eb_score"], places=8)

    def test_new_eb_features_zero_lookahead_and_precision(self):
        base = pd.DataFrame(
            [
                {
                    "movie_id": "m1", "title": "F1", "release_date": "2022-01-10",
                    "director": "DirA", "writer": "WrA", "studio": "A24",
                    "primary_genre": "Drama", "mpaa_rating": "R", "release_window": "awards_q4",
                    "is_sequel": 0, "is_franchise": 0, "runtime_min": 115,
                    "budget_usd": 12_000_000, "is_festival_premiere": 1,
                    "prev_installment_rt_score": np.nan, "has_prev_installment": 0,
                    "final_rt_score": 92.0,
                },
                {
                    "movie_id": "m2", "title": "F2", "release_date": "2023-02-10",
                    "director": "DirA", "writer": "WrA", "studio": "A24",
                    "primary_genre": "Drama", "mpaa_rating": "R", "release_window": "awards_q4",
                    "is_sequel": 1, "is_franchise": 1, "runtime_min": 120,
                    "budget_usd": np.nan, "is_festival_premiere": 0,
                    "prev_installment_rt_score": 92.0, "has_prev_installment": 1,
                    "final_rt_score": 84.0,
                },
                {
                    "movie_id": "m3", "title": "F3", "release_date": "2023-02-10",
                    "director": "DirA", "writer": "WrA", "studio": "A24",
                    "primary_genre": "Drama", "mpaa_rating": "R", "release_window": "awards_q4",
                    "is_sequel": 0, "is_franchise": 0, "runtime_min": 105,
                    "budget_usd": 200_000_000, "is_festival_premiere": 1,
                    "prev_installment_rt_score": np.nan, "has_prev_installment": 0,
                    "final_rt_score": 18.0,
                },
                {
                    "movie_id": "m4", "title": "F4", "release_date": "2024-03-10",
                    "director": "DirA", "writer": "WrA", "studio": "A24",
                    "primary_genre": "Drama", "mpaa_rating": "R", "release_window": "awards_q4",
                    "is_sequel": 0, "is_franchise": 0, "runtime_min": 110,
                    "budget_usd": 40_000_000, "is_festival_premiere": 0,
                    "prev_installment_rt_score": np.nan, "has_prev_installment": 0,
                    "final_rt_score": 70.0,
                },
            ]
        )
        mutated = base.copy()
        mutated.loc[mutated["movie_id"] == "m3", "final_rt_score"] = 99.0
        mutated.loc[mutated["movie_id"] == "m3", "budget_usd"] = 1_000_000.0
        mutated.loc[mutated["movie_id"] == "m4", "final_rt_score"] = 5.0

        f1 = build_pit_features(base)
        f2 = build_pit_features(mutated)

        # Zero-lookahead: mutating m3 (2023-02-10) and m4 (2024) must NOT change m1 or same-day m2
        for mid in ("m1", "m2"):
            r1 = f1[f1["movie_id"] == mid].iloc[0]
            r2 = f2[f2["movie_id"] == mid].iloc[0]
            for col in (
                "writer_eb_score",
                "writer_has_history",
                "mpaa_eb_score",
                "log_budget",
                "has_budget",
                "prev_installment_rt_score",
                "has_prev_installment",
                "is_festival_premiere",
                "director_eb_precision",
                "studio_eb_precision",
            ):
                self.assertAlmostEqual(float(r1[col]), float(r2[col]), places=8)

        # Verify expanding-window precision and history flags
        r_m1 = f1[f1["movie_id"] == "m1"].iloc[0]
        r_m2 = f1[f1["movie_id"] == "m2"].iloc[0]
        r_m4 = f1[f1["movie_id"] == "m4"].iloc[0]
        self.assertEqual(r_m1["writer_has_history"], 0.0)
        self.assertEqual(r_m1["director_eb_precision"], 0.0)
        self.assertEqual(r_m1["is_festival_premiere"], 1.0)
        self.assertEqual(r_m2["writer_has_history"], 1.0)
        self.assertAlmostEqual(r_m2["director_eb_precision"], 1.0 / (1.0 + 2.0), places=6)
        self.assertGreater(r_m4["director_eb_precision"], r_m2["director_eb_precision"])
        self.assertEqual(r_m2["has_prev_installment"], 1.0)
        self.assertAlmostEqual(r_m2["prev_installment_rt_score"], 92.0, places=6)
        self.assertEqual(r_m4["has_prev_installment"], 0.0)
        self.assertAlmostEqual(r_m4["prev_installment_rt_score"], r_m4["global_prior_mean"], places=6)
        # m4 sees m3's score, so mutating m3 DOES change m4's writer_eb_score
        self.assertNotAlmostEqual(
            float(f1[f1["movie_id"] == "m4"].iloc[0]["writer_eb_score"]),
            float(f2[f2["movie_id"] == "m4"].iloc[0]["writer_eb_score"]),
            places=4,
        )

    def test_ingestion_normalizers(self):
        self.assertEqual(normalize_movie_title("Dune: Part Two Rotten Tomatoes score?"), "Dune: Part Two")
        self.assertEqual(classify_release_window("2025-12-19"), "awards_q4")
        self.assertEqual(classify_release_window("2025-07-04"), "summer_tentpole")
        self.assertEqual(detect_sequel_or_franchise("Zootopia 2"), (1, 1))


class TestRegimeAPriorAndRegimeBUpdater(unittest.TestCase):
    def test_beta_dist_and_crps_ordering(self):
        sharp_good = beta_from_mean_std(80.0, 6.0)
        wide_good = beta_from_mean_std(80.0, 20.0)
        wrong = beta_from_mean_std(35.0, 8.0)

        self.assertAlmostEqual(sharp_good.mean_score, 80.0, places=2)
        self.assertGreater(sharp_good.survival(70.0), sharp_good.survival(85.0))
        self.assertLess(sharp_good.crps(80.0), wide_good.crps(80.0))
        self.assertLess(wide_good.crps(80.0), wrong.crps(80.0))

    def test_market_ladder_to_beta_and_crps(self):
        ladder = [(40.0, 0.90), (60.0, 0.65), (80.0, 0.20)]
        d = market_ladder_to_beta(ladder)
        self.assertTrue(55.0 <= d.mean_score <= 75.0)
        self.assertGreater(market_ladder_crps(ladder, 10.0), market_ladder_crps(ladder, 65.0))

    def test_regime_b_shrinks_positive_early_bias_and_tightens_with_k(self):
        prior = beta_from_mean_std(60.0, 14.0)
        updater = RegimeBBayesianUpdater(decay_k=28.0, overdispersion_eta=0.55)
        updater.delta_base_ = 0.35
        updater.delta_franchise_ = 0.10
        updater.top_critic_damp_ = 0.20

        # Early 15 reviews are 12/15 = 80% fresh (inflated by press junkets)
        res15 = updater.update(prior, n_fresh=12, k_reviews=15, top_critic_share=0.20, is_franchise=1, n_total=180)
        # Bias-corrected posterior must sit strictly below naive 80%
        self.assertLess(res15.posterior.mean_score, 80.0)
        self.assertGreater(res15.posterior.mean_score, 60.0)

        # At k=40 reviews with same 80% rate, posterior should tighten and move closer to data
        res40 = updater.update(prior, n_fresh=32, k_reviews=40, top_critic_share=0.35, is_franchise=1, n_total=180)
        self.assertLess(res40.posterior.std_score, res15.posterior.std_score)

        # Exact Beta-Binomial strike survival is monotonically non-increasing in K
        s60 = updater.exact_strike_survival(prior, 12, 15, strike=60.0)
        s80 = updater.exact_strike_survival(prior, 12, 15, strike=80.0)
        self.assertGreater(s60, s80)

    def test_review_trajectory_matches_final_score(self):
        df = generate_empirical_review_trajectory("m_test", final_rt_score=75.0, close_ts=1750000000, total_reviews=200)
        self.assertEqual(len(df), 200)
        self.assertAlmostEqual(df["is_fresh"].mean() * 100.0, 75.0, places=4)
        self.assertTrue((df["review_ts"] <= 1750000000).all())


class TestMetricsAndKellyBacktest(unittest.TestCase):
    def test_binary_kelly_net_of_fee(self):
        # p=0.60, ask=0.50, fee=0.0 -> f* = (0.60 - 0.50) / (1 - 0.50) = 0.20
        self.assertAlmostEqual(binary_kelly_fraction(0.60, 0.50, 0.0), 0.20, places=6)
        # Positive fee strictly reduces Kelly fraction
        self.assertLess(binary_kelly_fraction(0.60, 0.50, 0.0175), 0.20)
        # Negative edge -> 0.0
        self.assertEqual(binary_kelly_fraction(0.45, 0.50, 0.01), 0.0)

    def test_bss_and_kelly_backtest_risk_cap(self):
        df = pd.DataFrame(
            [
                {"event_id": f"E{i}", "close_ts": 1000 + i * 100, "title": f"M{i}", "strike": 60.0,
                 "mid_price": 0.65, "yes_bid": 0.63, "yes_ask": 0.67, "outcome_yes": 0 if i % 3 != 0 else 1,
                 "p_mod": 0.35}
                for i in range(15)
            ]
        )
        bss = movie_clustered_bss(df, "p_mod", "mid_price", n_boot=300)
        self.assertGreater(bss["point"], 0.0)

        bt = run_fractional_kelly_backtest(
            df, "p_mod", execution="taker", kelly_mult=0.25, max_movie_risk_pct=0.03, min_edge=0.03
        )
        self.assertGreater(bt.summary["n_trades"], 0)
        self.assertTrue((bt.trades["stake_frac"] <= 0.030001).all())


class TestUpgradedDistributionalModels(unittest.TestCase):
    @staticmethod
    def _make_synthetic_features(n: int = 80) -> pd.DataFrame:
        rng = np.random.default_rng(123)
        directors = ["DirGood", "DirMid", "DirBad", "Unknown"]
        writers = ["WrGood", "WrMid", "WrBad", "Unknown"]
        studios = ["A24", "Disney", "Universal", "Indie/Other"]
        genres = ["Drama", "Action", "Comedy", "Horror"]
        mpaas = ["R", "PG-13", "PG"]
        windows = ["awards_q4", "summer_tentpole", "spring_oct", "dump_window"]

        rows = []
        base_date = pd.Timestamp("2020-01-15")
        for i in range(n):
            d = directors[i % len(directors)]
            w = writers[(i // 2) % len(writers)]
            s = studios[i % len(studios)]
            g = genres[(i // 3) % len(genres)]
            mp = mpaas[i % len(mpaas)]
            win = windows[i % len(windows)]
            is_fest = int(s == "A24" or win == "awards_q4")
            is_seq = int(i % 5 == 0)
            is_fra = int(is_seq or s == "Disney")
            budget = float(rng.uniform(5e6, 180e6)) if i % 4 != 0 else np.nan
            prev_rt = float(rng.uniform(45.0, 90.0)) if is_seq else np.nan

            # Construct realistic signal
            true_score = 62.0
            if d == "DirGood":
                true_score += 18.0
            elif d == "DirBad":
                true_score -= 18.0
            if w == "WrGood":
                true_score += 8.0
            elif w == "WrBad":
                true_score -= 8.0
            if is_fest:
                true_score += 9.0
            if win == "dump_window":
                true_score -= 10.0
            if is_seq and not np.isnan(prev_rt):
                true_score = 0.5 * true_score + 0.5 * prev_rt
            score = float(np.clip(true_score + rng.normal(0.0, 9.0), 5.0, 98.0))

            rows.append(
                {
                    "movie_id": f"m_{i:03d}",
                    "title": f"Film {i}",
                    "release_date": (base_date + pd.Timedelta(days=int(i * 18))).strftime("%Y-%m-%d"),
                    "source": "kalshi" if i >= n - 20 else "tmdb",
                    "director": d,
                    "writer": w,
                    "studio": s,
                    "primary_genre": g,
                    "mpaa_rating": mp,
                    "release_window": win,
                    "is_sequel": is_seq,
                    "is_franchise": is_fra,
                    "runtime_min": float(rng.uniform(90, 145)),
                    "budget_usd": budget,
                    "is_festival_premiere": is_fest,
                    "prev_installment_rt_score": prev_rt,
                    "has_prev_installment": int(is_seq),
                    "final_rt_score": score,
                }
            )
        return build_pit_features(pd.DataFrame(rows))

    def test_hierarchical_gbdt_and_ensemble_fit_and_predict(self):
        feat_df = self._make_synthetic_features(n=80)
        train_df = feat_df.iloc[:65].copy()
        test_row = feat_df.iloc[70]

        hier = HierarchicalEBBetaPrior(meta_alpha=25.0, scale_alpha=40.0).fit(train_df)
        gbdt = HistGBDTDistributionalPrior(
            max_depth=3,
            l2_regularization=5.0,
            min_samples_leaf=15,
            max_iter=80,
            cohort_weighting=True,
        ).fit(train_df)
        ens = EnsembleDistributionalPrior(cohort_weighting=True).fit(train_df)

        for model in (hier, gbdt, ens):
            dist = model.predict_dist(test_row)
            self.assertIsInstance(dist, BetaScoreDist)
            self.assertGreater(dist.alpha, 0.0)
            self.assertGreater(dist.beta, 0.0)
            self.assertTrue(0.0 < dist.mean_score < 100.0)
            self.assertTrue(0.0 < dist.std_score < 50.0)
            # CDF must be monotonically non-decreasing
            self.assertLessEqual(dist.cdf(30.0), dist.cdf(60.0))
            self.assertLessEqual(dist.cdf(60.0), dist.cdf(85.0))
            # CRPS must be lower at predicted mean than at an extreme wrong score
            far_score = 5.0 if dist.mean_score > 50.0 else 95.0
            self.assertLess(dist.crps(dist.mean_score), dist.crps(far_score))

        # Verify ExtraTrees, MLP, Quantile-GBDT, LightGBM, XGBoost, and CatBoost fit & predict cleanly
        for cls, kw in (
            (ExtraTreesDistributionalPrior, {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 4}),
            (MLPDistributionalPrior, {"hidden_layer_sizes": (16,), "max_iter": 100}),
            (QuantileGBDTDistributionalPrior, {"max_iter": 20, "min_samples_leaf": 5}),
            (LightGBMDistributionalPrior, {"n_estimators": 20, "max_depth": 3, "num_leaves": 7}),
            (XGBoostDistributionalPrior, {"n_estimators": 20, "max_depth": 3}),
            (CatBoostDistributionalPrior, {"iterations": 25, "depth": 4}),
        ):
            mod = cls(**kw).fit(train_df)
            d = mod.predict_dist(test_row)
            self.assertIsInstance(d, BetaScoreDist)
            self.assertTrue(0.0 < d.mean_score < 100.0)
            self.assertGreater(d.survival(40.0), d.survival(80.0))

    def test_epistemic_uncertainty_widens_when_base_models_disagree(self):
        # Agreeing models: identical mean=70, std=12
        agree = combine_beta_mixture(
            [
                beta_from_mean_std(70.0, 12.0),
                beta_from_mean_std(70.0, 12.0),
                beta_from_mean_std(70.0, 12.0),
            ],
            weights=(0.30, 0.35, 0.35),
        )
        # Disagreeing models: same within-model std=12, same weighted mean=70, but spread means
        disagree = combine_beta_mixture(
            [
                beta_from_mean_std(50.0, 12.0),
                beta_from_mean_std(70.0, 12.0),
                beta_from_mean_std(87.142857, 12.0),
            ],
            weights=(0.30, 0.35, 0.35),
        )
        self.assertAlmostEqual(agree.mean_score, disagree.mean_score, places=0)
        # Epistemic disagreement variance must strictly widen std_score
        self.assertGreater(disagree.std_score, agree.std_score + 4.0)

    def test_fit_market_anchored_logit_shrinks_slope_toward_one(self):
        rng = np.random.default_rng(7)
        n = 120
        mkt_logit = rng.normal(0.0, 1.2, size=n)
        extra_feat = rng.normal(0.0, 1.0, size=n)
        # Generate outcomes with true slope=0.35 and large intercept=0.8
        p_true = 1.0 / (1.0 + np.exp(-(0.8 + 0.35 * mkt_logit + 0.5 * extra_feat)))
        y = (rng.uniform(0.0, 1.0, size=n) < p_true).astype(float)
        X = np.column_stack([mkt_logit, extra_feat])

        weak = fit_market_anchored_logit(X, y, lam_intercept=0.1, lam_slope=0.1, lam_feats=0.1)
        strong = fit_market_anchored_logit(X, y, lam_intercept=500.0, lam_slope=500.0, lam_feats=500.0)

        # Under strong regularization, slope shrinks tightly toward 1.0 (closer to 1.0 than weak)
        self.assertLess(abs(strong[1] - 1.0), abs(weak[1] - 1.0))
        self.assertAlmostEqual(float(strong[1]), 1.0, places=1)
        # Intercept and extra feature shrink toward 0.0
        self.assertLess(abs(strong[0]), abs(weak[0]))
        self.assertLess(abs(strong[2]), abs(weak[2]))


if __name__ == "__main__":
    unittest.main()
