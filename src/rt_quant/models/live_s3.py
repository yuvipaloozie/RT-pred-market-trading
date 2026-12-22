"""Phase 6 live scoring. Legacy bundle scoring remains available for archival studies."""
from __future__ import annotations

import math
from rt_quant.models import phase6
from rt_quant.models.prior import beta_from_mean_std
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
    cat_model: Optional[CatBoostDistributionalPrior]
    ridge_model: Optional[RegimeADistributionalPrior]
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
    by_horizon: Optional[dict[int, tuple]] = None


class S3LiveScorer:
    """Refits from as-of observations on each scan. Never unpickles stale model artifacts."""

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

        # Keep the old signature for CLI callers. Refit all four independent
        # horizons from raw inputs to prevent cross-horizon/cache leakage.
        now = datetime.now(timezone.utc)
        entry = int(now.timestamp()) if as_of_ts is None else int(as_of_ts)
        frame = phase6.load_quotes(self.store_dir)
        fits = {h: phase6.walk(frame, h, True, as_of=entry) for h in phase6.HORIZONS}
        # Top-level coefficients describe T-7 for backward-compatible diagnostics.
        _, m2, m3, n, events, _ = fits[7]
        self.bundle = S3TrainedBundle(
            trained_at=now.isoformat(), movies_mtime=0., n_train_movies=events,
            n_cal_contracts=n, cat_model=None, ridge_model=None,
            theta=(*m3, 0.), theta_m2=tuple(m2), hist_movies_tail=pd.DataFrame(),
            model_version=phase6.VERSION, cal_as_of_ts=entry,
            cal_source="phase6_oos_from_raw_settlements", by_horizon=fits,
        )
        return self.bundle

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
        """Only legacy bundles require external metadata for predictions."""
        if self.bundle and self.bundle.by_horizon is not None:
            return {}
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

        phase6_fit = self.bundle.by_horizon
        if phase6_fit is not None:
            horizon = min(phase6.HORIZONS, key=lambda h: abs(h-float(days_to_close or 7)))
            markets = [
                dict(m, mid_price=round((m["yes_bid"] + m["yes_ask"])/2, 4))
                for m in markets if 0 < m["yes_bid"] <= m["yes_ask"] < 1
            ]
            ladder = [(float(m["strike"]), m["mid_price"]) for m in markets]
            mkt_dist = market_ladder_to_beta(ladder)
            pm2, pm3, _, prior, _ = phase6.score(phase6_fit[horizon], movie_title, ladder)
            # Dispersion is market-implied, not a historical forecast of error.
            d_ens = d_ridge = beta_from_mean_std(prior, mkt_dist.std_score)
        else:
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

        for i, m in enumerate(markets):
            strike = float(m["strike"])
            mid = float(np.clip(m["mid_price"], 0.01, 0.99))
            yes_bid = float(np.clip(m["yes_bid"], 0.01, 0.99))
            yes_ask = float(np.clip(m["yes_ask"], 0.01, 0.99))
            pre_drift = float(drift_map.get(m["ticker"], 0.0))
            yes_bid_depth = int(m.get("yes_bid_depth", 0))
            yes_ask_depth = int(m.get("yes_ask_depth", 0))
            has_depth_info = ("yes_bid_depth" in m) or ("yes_ask_depth" in m)

            if phase6_fit is not None:
                p_m2_yes, p_reg_a = float(pm2[i]), float(pm3[i])
                p_cat_k = None
            else:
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
                "p_catboost": None if p_cat_k is None else round(p_cat_k, 4),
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

