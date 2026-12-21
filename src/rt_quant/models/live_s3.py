"""Live S3-Pure Regime A scoring pipeline (Base-Rate v2 `v2_super_stack` + M3-Pure calibrator).

Trains strictly on historical films in `data/pit_store/` (zero lookahead):
  1. `BaseRateV2SuperStack` (0.27 CatBoost + 0.18 Logit-Ridge + 0.30 ExtraTrees +
     0.15 XGBoost + 0.10 ElasticNet over 75 PIT numeric + 7 categorical features)
  2. Market-Anchored M3-Pure logistic calibrator (`fit_market_anchored_logit`) fitted
     strictly on non-festival (`is_festival_premiere == 0`) historical Kalshi T-7d contracts.

For upcoming live Kalshi films, enforces Regime A purity (`5 <= DTE <= 14`, 0 live RT
reviews, non-festival, `35-92c`, `min_edge >= 3c`, `spread <= 6c`) for dual-sleeve paper
trading (`S3_PURE_2STRIKE` primary + `S3_PURE_1STRIKE` shadow, 0.15x Kelly / 3% movie cap).
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import numpy as np
import pandas as pd

from rt_quant.backtest.friction import kalshi_taker_fee
from rt_quant.backtest.kelly import binary_kelly_fraction
from rt_quant.backtest import logit, sigmoid
from rt_quant.execution.paper_ledger import (
    S3_KELLY_MULT,
    S3_MAX_MOVIE_RISK_PCT,
    S3_MAX_PRICE,
    S3_MAX_SPREAD,
    S3_MIN_EDGE,
    S3_MIN_PRICE,
    classify_embargo_status,
    compute_depth_fill,
)
from rt_quant.features.eb_features import build_pit_features
from rt_quant.ingestion.tmdb import (
    TMDBCollector,
    classify_release_window,
    detect_sequel_or_franchise,
)
from rt_quant.models.prior import RegimeADistributionalPrior, market_ladder_to_beta
from rt_quant.models.distributional_gbdt import (
    ExtraTreesDistributionalPrior,
    combine_beta_mixture,
    fit_market_anchored_logit,
)
from rt_quant.models.gradient_boosted_priors import (
    CAT_COLUMNS,
    CatBoostDistributionalPrior,
    XGBoostDistributionalPrior,
)
from rt_quant.models.baserate_v2 import (
    V2_FEATURE_COLUMNS,
    ElasticNetLogitPrior,
    fetch_live_v2_enrichment,
    load_phase2b_enriched_features,
)
from rt_quant.store.pit_store import PITStore

DEFAULT_STORE_DIR = Path("data/pit_store")
DEFAULT_PHASE2B_DIR = Path("data/phase2b")
DEFAULT_MODEL_CACHE = DEFAULT_STORE_DIR / "s3_pure_live_model_v2.pkl"


@dataclass
class S3TrainedBundle:
    trained_at: str
    movies_mtime: float
    n_train_movies: int
    n_cal_contracts: int
    cat_model: CatBoostDistributionalPrior
    ridge_model: RegimeADistributionalPrior
    theta: tuple[float, float, float, float, float]  # (a_cal, b_cal, c_ens, c_hype, c_drift)
    hist_movies_tail: pd.DataFrame  # minimal columns needed to append a live film for EB lookup
    model_version: str = "v2_super_stack"
    et_model: Optional[ExtraTreesDistributionalPrior] = None
    xgb_model: Optional[XGBoostDistributionalPrior] = None
    enet_model: Optional[ElasticNetLogitPrior] = None
    phase2b_dir: str = str(DEFAULT_PHASE2B_DIR)
    theta_m2: tuple[float, float] = (-0.15, 1.0)  # Market-Only M2 (a_m2, b_m2)
    cal_source: str = "oos_parquet"
    cal_as_of_ts: Optional[int] = None


def _load_oos_prior_means(store_dir: Path) -> dict[str, float]:
    """Load strictly out-of-sample `ens_prior_mean` from `oos_movies.parquet` via DuckDB."""
    oos_path = Path(store_dir) / "oos_movies.parquet"
    if not oos_path.exists():
        return {}
    con = duckdb.connect()
    try:
        escaped = str(oos_path).replace("'", "''")
        df = con.execute(
            f"SELECT movie_id, ens_prior_mean FROM read_parquet('{escaped}') WHERE ens_prior_mean IS NOT NULL"
        ).df()
    except Exception:
        return {}
    finally:
        con.close()
    out: dict[str, float] = {}
    for _, row in df.iterrows():
        val = float(row["ens_prior_mean"])
        if math.isfinite(val):
            out[str(row["movie_id"])] = val
    return out


def _compute_chronological_oof_means(
    valid_all: pd.DataFrame,
    target_movie_ids: list[str],
    fcols: Optional[list[str]] = None,
    min_train: int = 30,
) -> dict[str, float]:
    """Compute strictly chronological expanding-window OOF fundamental means.

    For every target movie, trains ONLY on historical movies with
    `release_date < target_release_date` (never including the target movie or any
    simultaneous/future movie), eliminating in-sample stacking leakage.
    """
    if valid_all.empty or not target_movie_ids:
        return {}
    ordered = valid_all.sort_values("release_date").reset_index(drop=True)
    target_set = set(str(m) for m in target_movie_ids)
    targets = ordered[ordered["movie_id"].astype(str).isin(target_set)]
    if targets.empty:
        return {}

    oof_means: dict[str, float] = {}
    for rel_date, grp in targets.groupby("release_date", sort=True):
        train_df = ordered[ordered["release_date"] < rel_date]
        if len(train_df) < min_train:
            continue
        ridge_kw: dict[str, Any] = {"ridge_alpha": 30.0, "scale_alpha": 50.0}
        if fcols is not None:
            ridge_kw["feature_cols"] = fcols
        m_r = RegimeADistributionalPrior(**ridge_kw).fit(train_df)
        for _, row in grp.iterrows():
            oof_means[str(row["movie_id"])] = float(m_r.predict_dist(row).mean_score)
    return oof_means


class S3LiveScorer:
    """Trains or loads the cached S3 Regime A model and scores upcoming Kalshi RT events."""

    def __init__(
        self,
        store_dir: str | Path = DEFAULT_STORE_DIR,
        cache_path: str | Path = DEFAULT_MODEL_CACHE,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.cache_path = Path(cache_path)
        self.bundle: Optional[S3TrainedBundle] = None

    def load_or_train(
        self,
        force_retrain: bool = False,
        as_of_ts: Optional[int] = None,
    ) -> S3TrainedBundle:
        movies_path = self.store_dir / "movies.parquet"
        movies_mtime = movies_path.stat().st_mtime if movies_path.exists() else 0.0

        if not force_retrain and as_of_ts is None and self.cache_path.exists():
            try:
                with open(self.cache_path, "rb") as fh:
                    cached: S3TrainedBundle = pickle.load(fh)
                if (
                    abs(cached.movies_mtime - movies_mtime) < 1e-6
                    and getattr(cached, "cal_source", None) is not None
                    and getattr(cached, "theta_m2", None) is not None
                ):
                    self.bundle = cached
                    return cached
            except Exception:
                pass

        entry_ts = int(as_of_ts) if as_of_ts is not None else int(datetime.now(timezone.utc).timestamp())

        with PITStore(self.store_dir) as store:
            store.register_existing()
            movies_df = store.con.execute("SELECT * FROM movies ORDER BY release_date ASC").df()
            pageviews_df = store.con.execute("SELECT * FROM pageviews").df()
            snaps_all = store.query_market_snapshots(venue="kalshi")

        feat_df = build_pit_features(movies_df, pageviews_df)
        phase2b_dir = self.store_dir.parent / "phase2b"
        use_v2 = (phase2b_dir / "sprint3_features.parquet").exists()
        if use_v2:
            feat_df, _ = load_phase2b_enriched_features(feat_df, phase2b_dir, self.store_dir)
            fcols = V2_FEATURE_COLUMNS
        else:
            fcols = None

        valid_all = feat_df.dropna(subset=["final_rt_score"]).copy()
        valid_modern = valid_all[valid_all["release_date"] >= "2016-01-01"].copy()
        if len(valid_modern) < 100:
            valid_modern = valid_all

        # 1) Fit M3-Pure & Market-Only M2 calibrators using STRICTLY OOF fundamental
        # predictions and strictly settled historical contracts (`train_close_ts < entry_ts`).
        # Never use in-sample predictions from the full-history models!
        snaps_t7 = snaps_all[snaps_all["horizon_days"] == 7].copy()
        snaps_t14 = snaps_all[snaps_all["horizon_days"] == 14].copy()
        t14_map = dict(zip(snaps_t14["ticker"], snaps_t14["mid_price"].astype(float)))
        snaps_t7["pre_drift_14_7"] = (snaps_t7["mid_price"] - snaps_t7["ticker"].map(t14_map)).fillna(0.0)

        # Enforce strict chronological causality: train_close_ts < entry_ts
        if "close_ts" in snaps_t7.columns:
            close_num = pd.to_numeric(snaps_t7["close_ts"], errors="coerce")
            snaps_t7 = snaps_t7[close_num.notna() & (close_num < float(entry_ts))].copy()

        oos_means = _load_oos_prior_means(self.store_dir)
        feat_by_mid = {str(r["movie_id"]): r for _, r in valid_all.iterrows()}

        cal_mids = [
            str(mid)
            for mid in snaps_t7["movie_id"].dropna().astype(str).unique()
            if str(mid) in feat_by_mid
            and int(feat_by_mid[str(mid)].get("is_festival_premiere", 0) or 0) == 0
        ]
        missing_mids = [m for m in cal_mids if m not in oos_means]
        oof_fallback = (
            _compute_chronological_oof_means(valid_all, missing_mids, fcols=fcols)
            if missing_mids
            else {}
        )
        oof_prior_map: dict[str, float] = {**oof_fallback, **oos_means}

        if oos_means and oof_fallback:
            cal_source = "oos_parquet+chronological_oof"
        elif oos_means:
            cal_source = "oos_parquet"
        else:
            cal_source = "chronological_oof"

        X_rows: list[list[float]] = []
        X_m2_rows: list[list[float]] = []
        y_rows: list[int] = []

        for mid, grp in snaps_t7.groupby("movie_id"):
            mid_str = str(mid)
            frow = feat_by_mid.get(mid_str)
            if frow is None:
                continue
            # Regime A Purity: exclude festival premieres from M3-Pure / M2 logistic calibration
            if int(frow.get("is_festival_premiere", 0) or 0) == 1:
                continue
            oof_mean = oof_prior_map.get(mid_str)
            if oof_mean is None:
                continue
            ladder = list(zip(grp["strike"].astype(float), grp["mid_price"].astype(float)))
            mkt_d = market_ladder_to_beta(ladder)
            ens_diff_z = (float(oof_mean) - mkt_d.mean_score) / 25.0
            hype_div = float(np.clip(frow.get("hype_base_divergence", 0.0), -3.0, 3.0))
            for _, cr in grp.iterrows():
                if pd.isna(cr.get("outcome_yes")):
                    continue
                if "close_ts" in cr and not pd.isna(cr.get("close_ts")):
                    if int(cr["close_ts"]) >= entry_ts:
                        continue
                p_m = float(np.clip(cr["mid_price"], 0.01, 0.99))
                drift = float(cr.get("pre_drift_14_7", 0.0))
                lm = logit(p_m)
                X_rows.append([lm, ens_diff_z, hype_div, drift])
                X_m2_rows.append([lm])
                y_rows.append(int(cr["outcome_yes"]))

        if len(y_rows) >= 25 and len(set(y_rows)) == 2:
            y_arr = np.asarray(y_rows, dtype=float)
            theta_arr = fit_market_anchored_logit(
                np.asarray(X_rows, dtype=float),
                y_arr,
                lam_intercept=2.0,
                lam_slope=4.0,
                lam_feats=14.0,
            )
            theta = (
                float(theta_arr[0]),
                float(np.clip(theta_arr[1], 0.85, 1.90)),
                float(theta_arr[2]),
                float(theta_arr[3]),
                float(theta_arr[4]),
            )
            theta_m2_arr = fit_market_anchored_logit(
                np.asarray(X_m2_rows, dtype=float),
                y_arr,
                lam_intercept=2.0,
                lam_slope=4.0,
                lam_feats=14.0,
            )
            theta_m2 = (
                float(theta_m2_arr[0]),
                float(np.clip(theta_m2_arr[1], 0.85, 1.90)),
            )
        else:
            theta = (-0.15, 1.0, 0.0, 0.0, 0.0)
            theta_m2 = (-0.15, 1.0)

        # 2) Fit full-history fundamental models ONLY for scoring brand-new future live movies
        if use_v2:
            m_ridge = RegimeADistributionalPrior(feature_cols=fcols, ridge_alpha=30.0, scale_alpha=50.0).fit(valid_all)
            m_cat = CatBoostDistributionalPrior(feature_cols=fcols, cat_cols=CAT_COLUMNS, iterations=220, depth=5, cohort_weighting=True).fit(valid_modern)
            m_et = ExtraTreesDistributionalPrior(feature_cols=fcols, n_estimators=140, max_depth=9, min_samples_leaf=8, cohort_weighting=True).fit(valid_modern)
            m_xgb = XGBoostDistributionalPrior(feature_cols=fcols, n_estimators=110, max_depth=3, cohort_weighting=True).fit(valid_modern)
            m_enet = ElasticNetLogitPrior(feature_cols=fcols, alpha=0.05, l1_ratio=0.30).fit(valid_all)
            model_ver = "v2_super_stack"
        else:
            m_ridge = RegimeADistributionalPrior(ridge_alpha=30.0, scale_alpha=50.0).fit(valid_all)
            m_cat = CatBoostDistributionalPrior(iterations=220, depth=5, cohort_weighting=True).fit(valid_modern)
            m_et = m_xgb = m_enet = None
            model_ver = "v1_cat_ridge"

        keep_cols = [
            c
            for c in [
                "movie_id", "title", "release_date", "director", "writer", "lead_actor",
                "producer", "studio", "primary_genre", "mpaa_rating", "release_window",
                "is_sequel", "is_franchise", "is_festival_premiere", "runtime_min",
                "budget_usd", "prev_installment_rt_score", "has_prev_installment",
                "final_rt_score", "source", "wiki_edits_30d", "wiki_bytes_pre",
                "trouble_nlp_count", "has_trouble_nlp",
            ]
            if c in movies_df.columns
        ]

        bundle = S3TrainedBundle(
            trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            movies_mtime=movies_mtime,
            n_train_movies=int(len(valid_all)),
            n_cal_contracts=int(len(y_rows)),
            cat_model=m_cat,
            ridge_model=m_ridge,
            theta=theta,
            hist_movies_tail=movies_df[keep_cols].copy(),
            model_version=model_ver,
            et_model=m_et,
            xgb_model=m_xgb,
            enet_model=m_enet,
            phase2b_dir=str(phase2b_dir),
            theta_m2=theta_m2,
            cal_source=cal_source,
            cal_as_of_ts=entry_ts,
        )

        if as_of_ts is None:
            try:
                with open(self.cache_path, "wb") as fh:
                    pickle.dump(bundle, fh)
            except Exception:
                pass

        self.bundle = bundle
        return bundle

    def _build_live_feature_row(
        self,
        event_ticker: str,
        movie_title: str,
        release_date: Optional[str],
        enrich_meta: bool = True,
    ) -> pd.Series:
        assert self.bundle is not None
        rel_str = (release_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
        is_seq, is_fra = detect_sequel_or_franchise(movie_title)

        meta: dict[str, Any] = {}
        if enrich_meta:
            try:
                meta = TMDBCollector(timeout=6).collect_movie(movie_title, rel_str) or {}
            except Exception:
                meta = {}

        live_id = f"live:{event_ticker}"
        live_row: dict[str, Any] = {
            "movie_id": live_id,
            "title": movie_title,
            "release_date": "2099-12-31",  # strictly after all historical movies for PIT EB lookup
            "director": meta.get("director") or "Unknown",
            "writer": meta.get("writer") or "Unknown",
            "lead_actor": meta.get("lead_actor") or "Unknown",
            "producer": meta.get("producer") or "Unknown",
            "studio": meta.get("studio") or "Indie/Other",
            "primary_genre": meta.get("primary_genre") or "Drama",
            "mpaa_rating": meta.get("mpaa_rating") or "Unknown",
            "release_window": classify_release_window(rel_str),
            "is_sequel": int(meta.get("is_sequel", is_seq)),
            "is_franchise": int(meta.get("is_franchise", is_fra)),
            "is_festival_premiere": int(meta.get("is_festival_premiere", 0)),
            "runtime_min": meta.get("runtime_min") or 110.0,
            "budget_usd": meta.get("budget_usd"),
            "prev_installment_rt_score": None,
            "has_prev_installment": 0,
            "final_rt_score": np.nan,
            "source": "kalshi_live",
        }

        if enrich_meta and getattr(self.bundle, "model_version", "v1") == "v2_super_stack":
            live_row.update(fetch_live_v2_enrichment(movie_title, rel_str))

        combined = pd.concat(
            [self.bundle.hist_movies_tail, pd.DataFrame([live_row])],
            ignore_index=True,
        )
        feat_all = build_pit_features(combined, pageviews_df=None)
        if getattr(self.bundle, "model_version", "v1") == "v2_super_stack":
            feat_all, _ = load_phase2b_enriched_features(
                feat_all, Path(self.bundle.phase2b_dir), self.store_dir
            )
        return feat_all[feat_all["movie_id"] == live_id].iloc[0]

    def build_live_features_batch(
        self,
        events: list[dict[str, Any]],
        meta_by_event: Optional[dict[str, dict[str, Any]]] = None,
    ) -> dict[str, pd.Series]:
        """Compute PIT EB features for all live events in one single pass."""
        assert self.bundle is not None
        meta_map = meta_by_event or {}
        live_rows: list[dict[str, Any]] = []
        id_map: dict[str, str] = {}

        for ev in events:
            ev_ticker = str(ev["event_ticker"])
            movie_title = str(ev["movie_title"])
            rel_str = (ev.get("release_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
            is_seq, is_fra = detect_sequel_or_franchise(movie_title)
            meta = meta_map.get(ev_ticker) or {}
            live_id = f"live:{ev_ticker}"
            id_map[live_id] = ev_ticker
            live_rows.append(
                {
                    "movie_id": live_id,
                    "title": movie_title,
                    "release_date": "2099-12-31",
                    "director": meta.get("director") or "Unknown",
                    "writer": meta.get("writer") or "Unknown",
                    "lead_actor": meta.get("lead_actor") or "Unknown",
                    "producer": meta.get("producer") or "Unknown",
                    "studio": meta.get("studio") or "Indie/Other",
                    "primary_genre": meta.get("primary_genre") or "Drama",
                    "mpaa_rating": meta.get("mpaa_rating") or "Unknown",
                    "release_window": classify_release_window(rel_str),
                    "is_sequel": int(meta.get("is_sequel", is_seq)),
                    "is_franchise": int(meta.get("is_franchise", is_fra)),
                    "is_festival_premiere": int(meta.get("is_festival_premiere", 0)),
                    "runtime_min": meta.get("runtime_min") or 110.0,
                    "budget_usd": meta.get("budget_usd"),
                    "prev_installment_rt_score": None,
                    "has_prev_installment": 0,
                    "final_rt_score": np.nan,
                    "source": "kalshi_live",
                }
            )

        if not live_rows:
            return {}

        if getattr(self.bundle, "model_version", "v1") == "v2_super_stack":
            from concurrent.futures import ThreadPoolExecutor
            def _enrich_one(r: dict[str, Any]) -> dict[str, Any]:
                ev_t = id_map[r["movie_id"]]
                ev_rel = next((e.get("release_date") for e in events if str(e["event_ticker"]) == ev_t), None)
                return {**r, **fetch_live_v2_enrichment(r["title"], ev_rel)}
            with ThreadPoolExecutor(max_workers=6) as pool:
                live_rows = list(pool.map(_enrich_one, live_rows))

        combined = pd.concat(
            [self.bundle.hist_movies_tail, pd.DataFrame(live_rows)],
            ignore_index=True,
        )
        feat_all = build_pit_features(combined, pageviews_df=None)
        if getattr(self.bundle, "model_version", "v1") == "v2_super_stack":
            feat_all, _ = load_phase2b_enriched_features(
                feat_all, Path(self.bundle.phase2b_dir), self.store_dir
            )
        live_feats = feat_all[feat_all["movie_id"].isin(id_map.keys())]
        return {id_map[str(r["movie_id"])]: r for _, r in live_feats.iterrows()}

    def score_event(
        self,
        event: dict[str, Any],
        bankroll: float,
        drift_by_ticker: Optional[dict[str, float]] = None,
        embargo_status: Optional[str] = None,
        enrich_meta: bool = True,
        precomputed_frow: Optional[pd.Series] = None,
    ) -> dict[str, Any]:
        """Score all strikes for a single live Kalshi RT event and pick at most 1 S3 order."""
        if self.bundle is None:
            self.load_or_train()
        assert self.bundle is not None

        ev_ticker = str(event["event_ticker"])
        series_ticker = str(event["series_ticker"])
        movie_title = str(event["movie_title"])
        release_date = event.get("release_date")
        close_ts = event.get("close_ts")
        days_to_close = event.get("days_to_close")
        markets = event.get("markets") or []
        drift_map = drift_by_ticker or {}

        frow = (
            precomputed_frow
            if precomputed_frow is not None
            else self._build_live_feature_row(
                ev_ticker, movie_title, release_date, enrich_meta=enrich_meta
            )
        )
        d_cat = self.bundle.cat_model.predict_dist(frow)
        d_ridge = self.bundle.ridge_model.predict_dist(frow)
        if (
            getattr(self.bundle, "model_version", "v1") == "v2_super_stack"
            and self.bundle.et_model is not None
            and self.bundle.xgb_model is not None
            and self.bundle.enet_model is not None
        ):
            d_et = self.bundle.et_model.predict_dist(frow)
            d_xgb = self.bundle.xgb_model.predict_dist(frow)
            d_en = self.bundle.enet_model.predict_dist(frow)
            d_ens = combine_beta_mixture(
                [d_cat, d_ridge, d_et, d_xgb, d_en],
                weights=(0.27, 0.18, 0.30, 0.15, 0.10),
            )
        else:
            d_ens = combine_beta_mixture([d_cat, d_ridge], weights=(0.60, 0.40))

        ladder = [(float(m["strike"]), float(m["mid_price"])) for m in markets]
        mkt_dist = market_ladder_to_beta(ladder)
        ens_diff_z = (d_ens.mean_score - mkt_dist.mean_score) / 25.0
        hype_div = float(np.clip(frow.get("hype_base_divergence", 0.0), -3.0, 3.0))

        a_cal, b_cal, c_ens, c_hype, c_drift = self.bundle.theta
        a_m2, b_m2 = getattr(self.bundle, "theta_m2", (-0.15, 1.0))
        emb_status = embargo_status or classify_embargo_status(days_to_close, 0.0)

        scored_strikes: list[dict[str, Any]] = []
        best_order_cand: Optional[dict[str, Any]] = None
        best_m2_cand: Optional[dict[str, Any]] = None
        port_a_cands: list[dict[str, Any]] = []

        for m in markets:
            strike = float(m["strike"])
            mid = float(np.clip(m["mid_price"], 0.01, 0.99))
            yes_bid = float(np.clip(m["yes_bid"], 0.01, 0.99))
            yes_ask = float(np.clip(m["yes_ask"], 0.01, 0.99))
            pre_drift = float(drift_map.get(m["ticker"], 0.0))
            yes_bid_depth = int(m.get("yes_bid_depth", 0))
            yes_ask_depth = int(m.get("yes_ask_depth", 0))
            has_depth_info = ("yes_bid_depth" in m) or ("yes_ask_depth" in m)

            p_reg_a = float(
                np.clip(
                    sigmoid(
                        a_cal
                        + b_cal * logit(mid)
                        + c_ens * ens_diff_z
                        + c_hype * hype_div
                        + c_drift * pre_drift
                    ),
                    0.005,
                    0.995,
                )
            )
            p_m2_yes = float(np.clip(sigmoid(a_m2 + b_m2 * logit(mid)), 0.005, 0.995))
            p_cat_k = float(d_cat.survival(strike))
            p_ridge_k = float(d_ridge.survival(strike))

            # Evaluate both YES and NO sides
            yes_taker = yes_ask
            yes_fee = kalshi_taker_fee(yes_taker)
            yes_taker_edge = p_reg_a - (yes_taker + yes_fee)
            yes_maker = yes_bid
            yes_maker_edge = p_reg_a - yes_maker

            no_prob = 1.0 - p_reg_a
            no_taker = round(1.0 - yes_bid, 4)
            no_fee = kalshi_taker_fee(no_taker)
            no_taker_edge = no_prob - (no_taker + no_fee)
            no_maker = round(1.0 - yes_ask, 4)
            no_maker_edge = no_prob - no_maker

            if no_taker_edge >= yes_taker_edge:
                best_side = "NO"
                p_side = no_prob
                mid_side = round(1.0 - mid, 4)
                taker_cost = no_taker
                taker_fee = no_fee
                taker_edge = no_taker_edge
                maker_cost = no_maker
                maker_edge = no_maker_edge
            else:
                best_side = "YES"
                p_side = p_reg_a
                mid_side = mid
                taker_cost = yes_taker
                taker_fee = yes_fee
                taker_edge = yes_taker_edge
                maker_cost = yes_maker
                maker_edge = yes_maker_edge

            eff_cost = taker_cost + taker_fee
            f_star = binary_kelly_fraction(p_side, taker_cost, taker_fee)
            stake_frac = min(S3_MAX_MOVIE_RISK_PCT, S3_KELLY_MULT * f_star)
            stake_usd = round(bankroll * stake_frac, 2)
            ev_roi = taker_edge / max(eff_cost, 1e-6)

            avail_depth_arg: Optional[int] = (
                (yes_bid_depth if best_side == "NO" else yes_ask_depth) if has_depth_info else None
            )
            depth_info = compute_depth_fill(stake_usd, taker_cost, avail_depth_arg)

            # S3-Pure Sleeve eligibility checks
            spread = round(max(0.0, yes_ask - yes_bid), 4)
            reject_reason = ""
            if emb_status == "RT_UNVERIFIED":
                reject_reason = "rt_status_unverified"
            elif emb_status == "POST_EMBARGO_RT_LIVE":
                reject_reason = "rt_reviews_live"
            elif emb_status == "FESTIVAL_REGIME_B":
                reject_reason = "festival_regime_b"
            elif emb_status == "POST_EMBARGO":
                reject_reason = "post_embargo"
            elif emb_status == "TOO_EARLY":
                reject_reason = "too_early_watchlist"
            elif emb_status != "PRE_EMBARGO_WINDOW":
                reject_reason = "outside_t14_t5_window"
            elif spread > S3_MAX_SPREAD + 1e-9:
                reject_reason = "spread_over_6c"
            elif not (S3_MIN_PRICE <= taker_cost <= S3_MAX_PRICE):
                reject_reason = "price_outside_35_92c"
            elif taker_edge < S3_MIN_EDGE:
                reject_reason = "edge_below_3c"
            elif stake_usd <= 0.0:
                reject_reason = "zero_kelly_size"

            eligible = reject_reason == ""

            # Portfolio A (Simple Filtered BUY NO: 35-92c, spread <= 6c, closest-to-50c)
            if (
                emb_status == "PRE_EMBARGO_WINDOW"
                and spread <= S3_MAX_SPREAD + 1e-9
                and S3_MIN_PRICE <= no_taker <= S3_MAX_PRICE
            ):
                port_a_cands.append(
                    {
                        "ticker": m["ticker"],
                        "strike": strike,
                        "best_side": "NO",
                        "model_prob_side": round(1.0 - mid, 4),
                        "market_mid_side": round(1.0 - mid, 4),
                        "taker_cost": round(no_taker, 4),
                        "maker_cost": round(no_maker, 4),
                        "spread": spread,
                        "embargo_status": emb_status,
                        "yes_bid_depth": yes_bid_depth,
                        "yes_ask_depth": yes_ask_depth,
                        "available_depth": yes_bid_depth if has_depth_info else None,
                        "_dist_50": abs(no_taker - 0.50),
                    }
                )

            # Portfolio B (Market-Only M2 logistic calibration: 35-92c, spread <= 6c, min_edge >= 3c)
            m2_yes_edge = p_m2_yes - (yes_taker + yes_fee)
            m2_no_prob = 1.0 - p_m2_yes
            m2_no_edge = m2_no_prob - (no_taker + no_fee)
            if m2_no_edge >= m2_yes_edge:
                m2_side = "NO"
                m2_p = m2_no_prob
                m2_mid_side = round(1.0 - mid, 4)
                m2_taker = no_taker
                m2_fee = no_fee
                m2_edge = m2_no_edge
                m2_maker = no_maker
            else:
                m2_side = "YES"
                m2_p = p_m2_yes
                m2_mid_side = mid
                m2_taker = yes_taker
                m2_fee = yes_fee
                m2_edge = m2_yes_edge
                m2_maker = yes_maker

            m2_f_star = binary_kelly_fraction(m2_p, m2_taker, m2_fee)
            m2_ev_roi = m2_edge / max(m2_taker + m2_fee, 1e-6)
            if (
                emb_status == "PRE_EMBARGO_WINDOW"
                and spread <= S3_MAX_SPREAD + 1e-9
                and S3_MIN_PRICE <= m2_taker <= S3_MAX_PRICE
                and m2_edge >= S3_MIN_EDGE
                and m2_f_star > 0.0
            ):
                m2_cand = {
                    "ticker": m["ticker"],
                    "strike": strike,
                    "best_side": m2_side,
                    "model_prob_side": round(m2_p, 4),
                    "market_mid_side": m2_mid_side,
                    "taker_cost": round(m2_taker, 4),
                    "maker_cost": round(m2_maker, 4),
                    "spread": spread,
                    "ev_roi": round(m2_ev_roi, 4),
                    "embargo_status": emb_status,
                    "yes_bid_depth": yes_bid_depth,
                    "yes_ask_depth": yes_ask_depth,
                    "available_depth": (
                        (yes_bid_depth if m2_side == "NO" else yes_ask_depth) if has_depth_info else None
                    ),
                }
                if best_m2_cand is None or m2_cand["ev_roi"] > best_m2_cand["ev_roi"]:
                    best_m2_cand = m2_cand

            strike_rec = {
                "event_ticker": ev_ticker,
                "series_ticker": series_ticker,
                "movie_title": movie_title,
                "release_date": release_date,
                "close_ts": close_ts,
                "days_to_close": days_to_close,
                "embargo_status": emb_status,
                "ticker": m["ticker"],
                "strike": strike,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "mid_price": mid,
                "spread": spread,
                "yes_bid_depth": yes_bid_depth,
                "yes_ask_depth": yes_ask_depth,
                "volume": float(m.get("volume", 0.0)),
                "open_interest": float(m.get("open_interest", 0.0)),
                "p_catboost": round(p_cat_k, 4),
                "p_ridge": round(p_ridge_k, 4),
                "model_version": getattr(self.bundle, "model_version", "v1_cat_ridge"),
                "p_ens_mean": round(d_ens.mean_score, 2),
                "p_ens_std": round(d_ens.std_score, 2),
                "mkt_implied_mean": round(mkt_dist.mean_score, 2),
                "p_regime_a": round(p_reg_a, 4),
                "p_market_cal": round(p_m2_yes, 4),
                "pre_drift_14_7": round(pre_drift, 4),
                "best_side": best_side,
                "model_prob_side": round(p_side, 4),
                "market_mid_side": round(mid_side, 4),
                "taker_cost": round(taker_cost, 4),
                "taker_fee": round(taker_fee, 5),
                "taker_edge": round(taker_edge, 4),
                "maker_cost": round(maker_cost, 4),
                "maker_edge": round(maker_edge, 4),
                "kelly_full": round(f_star, 5),
                "kelly_stake_usd": stake_usd,
                "ev_roi": round(ev_roi, 4),
                "s3_eligible": eligible,
                "reject_reason": reject_reason,
                "available_depth": depth_info["available_depth"],
                "requested_qty": depth_info["requested_qty"],
                "executable_qty": depth_info["executable_qty"],
                "fill_ratio": depth_info["fill_ratio"],
                "low_depth": depth_info["low_depth"],
            }
            scored_strikes.append(strike_rec)

            if eligible and (best_order_cand is None or ev_roi > best_order_cand["ev_roi"]):
                best_order_cand = strike_rec

        port_a_order: Optional[dict[str, Any]] = None
        if port_a_cands:
            port_a_cands.sort(key=lambda c: (c["_dist_50"], c["strike"]))
            port_a_order = {k: v for k, v in port_a_cands[0].items() if k != "_dist_50"}

        return {
            "event_ticker": ev_ticker,
            "series_ticker": series_ticker,
            "movie_title": movie_title,
            "release_date": release_date,
            "close_ts": close_ts,
            "days_to_close": days_to_close,
            "embargo_status": emb_status,
            "model_version": getattr(self.bundle, "model_version", "v1_cat_ridge"),
            "p_ens_mean": round(d_ens.mean_score, 2),
            "p_ens_std": round(d_ens.std_score, 2),
            "mkt_implied_mean": round(mkt_dist.mean_score, 2),
            "strikes": scored_strikes,
            "best_order": best_order_cand,
            "best_m2_order": best_m2_cand,
            "port_a_order": port_a_order,
        }
