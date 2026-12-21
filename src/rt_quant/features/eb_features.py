"""Strictly chronological (expanding-window) Empirical-Bayes feature engineering.

For every movie m released on date t_m, all director, writer, studio, genre, MPAA,
franchise, release-window, and budget priors are computed strictly from historical
movies with `release_date < t_m` (zero lookahead). Pre-release Wikimedia pageviews
are strictly filtered to `view_date <= t_m - horizon_days` (default `7d`).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "director_eb_score",
    "director_has_history",
    "director_eb_precision",
    "writer_eb_score",
    "writer_has_history",
    "lead_actor_eb_score",
    "lead_actor_has_history",
    "producer_eb_score",
    "producer_has_history",
    "studio_eb_score",
    "studio_eb_precision",
    "genre_eb_score",
    "mpaa_eb_score",
    "window_eb_score",
    "franchise_eb_score",
    "prev_installment_rt_score",
    "has_prev_installment",
    "is_sequel",
    "is_franchise",
    "is_festival_premiere",
    "is_awards_q4",
    "is_dump_window",
    "log_budget",
    "has_budget",
    "runtime_norm",
    "log_wiki_views_7d",
    "wiki_momentum",
    "hype_base_divergence",
    "log_wiki_edits_30d",
    "log_wiki_bytes_pre",
    "has_trouble_nlp",
    "trouble_nlp_count",
]


def _eb_shrink(sum_y: float, count: int, prior_mean: float, m_strength: float) -> float:
    return (sum_y + m_strength * prior_mean) / (count + m_strength)


def _clean_str(val: Any, default: str) -> str:
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return default
    return s


def _clean_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or pd.isna(val):
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clean_flag(val: Any) -> float:
    v = _clean_float(val, 0.0)
    return 1.0 if (v is not None and v > 0.0) else 0.0


def build_pit_features(
    movies_df: pd.DataFrame,
    pageviews_df: Optional[pd.DataFrame] = None,
    m_director: float = 2.0,
    m_studio: float = 5.0,
    m_genre: float = 8.0,
    m_window: float = 10.0,
    m_franchise: float = 10.0,
    m_writer: float = 2.5,
    m_mpaa: float = 8.0,
    m_actor: float = 2.5,
    m_producer: float = 3.0,
    horizon_days: int = 7,
) -> pd.DataFrame:
    """Compute strictly chronological expanding-window PIT features for every movie.

    Movies sharing the exact same `release_date` do NOT observe each other's scores
    or running medians. Backward-compatible if optional columns (`writer`,
    `mpaa_rating`, `budget_usd`, `is_festival_premiere`, `prev_installment_rt_score`,
    `has_prev_installment`) are omitted.
    """
    df = movies_df.copy()
    df["release_date"] = df["release_date"].astype(str).str.slice(0, 10)
    df = df.sort_values(["release_date", "movie_id"]).reset_index(drop=True)

    # Pre-aggregate PIT pageviews per movie strictly <= release_date - horizon_days
    pv_stats: dict[str, tuple[float, float]] = {}
    if pageviews_df is not None and not pageviews_df.empty:
        rel_map = dict(zip(df["movie_id"], pd.to_datetime(df["release_date"])))
        pv = pageviews_df.copy()
        pv["view_dt"] = pd.to_datetime(pv["view_date"])
        for mid, grp in pv.groupby("movie_id"):
            rel_dt = rel_map.get(mid)
            if rel_dt is None:
                continue
            cutoff = rel_dt - pd.Timedelta(days=int(horizon_days))
            sub = grp[grp["view_dt"] <= cutoff].sort_values("view_dt")
            if sub.empty:
                continue
            recent = float(sub.tail(7)["views"].mean())
            prior = sub.iloc[:-7]
            prior_mean_pv = float(prior["views"].mean()) if len(prior) > 0 else recent
            log_7 = math.log1p(max(0.0, recent))
            mom = math.log1p(max(0.0, recent)) - math.log1p(max(0.0, prior_mean_pv))
            pv_stats[mid] = (log_7, mom)

    # Expanding-window sufficient statistics (updated ONLY after a release_date batch finishes)
    glob_sum = 0.0
    glob_n = 0
    dir_stats: dict[str, list[float]] = {}
    writer_stats: dict[str, list[float]] = {}
    actor_stats: dict[str, list[float]] = {}
    producer_stats: dict[str, list[float]] = {}
    stu_stats: dict[str, list[float]] = {}
    gen_stats: dict[str, list[float]] = {}
    mpaa_stats: dict[str, list[float]] = {}
    win_stats: dict[str, list[float]] = {}
    fra_stats: dict[int, list[float]] = {}

    # Track running distributions strictly from prior release dates
    wiki_vals_seen: list[float] = []
    budget_logs_seen: list[float] = []
    wiki_edits_logs_seen: list[float] = []
    wiki_bytes_logs_seen: list[float] = []
    trouble_cnt_seen: list[float] = []
    has_trouble_seen: list[float] = []

    out_rows: list[dict] = []
    for rel_date, batch in df.groupby("release_date", sort=True):
        prior_mean = (glob_sum / glob_n) if glob_n >= 5 else 68.0
        wiki_mu = float(np.mean(wiki_vals_seen)) if len(wiki_vals_seen) >= 5 else 7.5
        wiki_sd = float(np.std(wiki_vals_seen)) if len(wiki_vals_seen) >= 5 else 2.0
        wiki_sd = max(wiki_sd, 0.5)
        running_log_budget_med = (
            float(np.median(budget_logs_seen))
            if len(budget_logs_seen) >= 3
            else math.log1p(35.0)
        )
        running_log_edits_med = (
            float(np.median(wiki_edits_logs_seen))
            if len(wiki_edits_logs_seen) >= 3
            else math.log1p(15.0)
        )
        running_log_bytes_med = (
            float(np.median(wiki_bytes_logs_seen))
            if len(wiki_bytes_logs_seen) >= 3
            else math.log1p(25000.0)
        )
        running_trouble_cnt_med = (
            float(np.median(trouble_cnt_seen))
            if len(trouble_cnt_seen) >= 3
            else 0.0
        )
        running_has_trouble_med = (
            float(np.median(has_trouble_seen))
            if len(has_trouble_seen) >= 3
            else 0.0
        )

        for _, r in batch.iterrows():
            mid = r["movie_id"]
            director = _clean_str(r.get("director"), "Unknown")
            writer = _clean_str(r.get("writer"), "Unknown")
            lead_actor = _clean_str(r.get("lead_actor"), "Unknown")
            producer = _clean_str(r.get("producer"), "Unknown")
            studio = _clean_str(r.get("studio"), "Indie/Other")
            genre = _clean_str(r.get("primary_genre"), "Drama")
            mpaa = _clean_str(r.get("mpaa_rating"), "Unknown")
            window = _clean_str(r.get("release_window"), "spring_oct")
            is_seq = int(_clean_flag(r.get("is_sequel")))
            is_fra = int(_clean_flag(r.get("is_franchise")))
            is_fest = _clean_flag(r.get("is_festival_premiere"))
            runtime = _clean_float(r.get("runtime_min"), 110.0) or 110.0

            d_sum, d_n = dir_stats.get(director, [0.0, 0.0])
            wr_sum, wr_n = writer_stats.get(writer, [0.0, 0.0])
            ac_sum, ac_n = actor_stats.get(lead_actor, [0.0, 0.0])
            pr_sum, pr_n = producer_stats.get(producer, [0.0, 0.0])
            s_sum, s_n = stu_stats.get(studio, [0.0, 0.0])
            g_sum, g_n = gen_stats.get(genre, [0.0, 0.0])
            mp_sum, mp_n = mpaa_stats.get(mpaa, [0.0, 0.0])
            w_sum, w_n = win_stats.get(window, [0.0, 0.0])
            f_sum, f_n = fra_stats.get(is_fra, [0.0, 0.0])

            # Treat "Unknown" director/writer/mpaa as uninformative (shrink fully to prior_mean)
            if director.lower() == "unknown":
                dir_eb = prior_mean
                dir_hist = 0.0
                dir_prec = 0.0
            else:
                dir_eb = _eb_shrink(d_sum, int(d_n), prior_mean, m_director)
                dir_hist = 1.0 if d_n > 0 else 0.0
                dir_prec = float(d_n) / (float(d_n) + m_director)

            if writer.lower() == "unknown":
                writer_eb = prior_mean
                writer_hist = 0.0
            else:
                writer_eb = _eb_shrink(wr_sum, int(wr_n), prior_mean, m_writer)
                writer_hist = 1.0 if wr_n > 0 else 0.0

            if lead_actor.lower() == "unknown":
                actor_eb = prior_mean
                actor_hist = 0.0
            else:
                actor_eb = _eb_shrink(ac_sum, int(ac_n), prior_mean, m_actor)
                actor_hist = 1.0 if ac_n > 0 else 0.0

            if producer.lower() == "unknown":
                producer_eb = prior_mean
                producer_hist = 0.0
            else:
                producer_eb = _eb_shrink(pr_sum, int(pr_n), prior_mean, m_producer)
                producer_hist = 1.0 if pr_n > 0 else 0.0

            stu_eb = _eb_shrink(s_sum, int(s_n), prior_mean, m_studio)
            stu_prec = float(s_n) / (float(s_n) + m_studio)
            gen_eb = _eb_shrink(g_sum, int(g_n), prior_mean, m_genre)
            mpaa_eb = (
                prior_mean
                if mpaa.lower() == "unknown"
                else _eb_shrink(mp_sum, int(mp_n), prior_mean, m_mpaa)
            )
            win_eb = _eb_shrink(w_sum, int(w_n), prior_mean, m_window)
            fra_eb = _eb_shrink(f_sum, int(f_n), prior_mean, m_franchise)

            # Budget (strictly PIT running median fallback)
            budget_raw = _clean_float(r.get("budget_usd"), None)
            if budget_raw is not None and budget_raw > 0.0:
                has_budget = 1.0
                log_budget = math.log1p(budget_raw / 1e6)
            else:
                has_budget = 0.0
                log_budget = running_log_budget_med

            # Prior installment RT score (strictly prior movie; filled with prior_mean if missing)
            prev_raw = _clean_float(r.get("prev_installment_rt_score"), None)
            has_prev_raw = r.get("has_prev_installment", None)
            has_prev_explicit = None if (has_prev_raw is None or pd.isna(has_prev_raw)) else _clean_flag(has_prev_raw)
            if prev_raw is not None and (has_prev_explicit is None or has_prev_explicit > 0.5):
                has_prev = 1.0
                prev_rt = float(np.clip(prev_raw, 0.0, 100.0))
            else:
                has_prev = 0.0
                prev_rt = prior_mean

            log_w, w_mom = pv_stats.get(mid, (wiki_mu, 0.0))
            hype_z = (log_w - wiki_mu) / wiki_sd
            base_z = (0.5 * stu_eb + 0.5 * gen_eb - prior_mean) / 15.0
            divergence = hype_z - base_z

            # Strictly PIT Wikipedia pre-release revision velocity & production-trouble NLP
            edits_raw = _clean_float(r.get("wiki_edits_30d"), None)
            log_wiki_edits_30d = (
                math.log1p(edits_raw)
                if (edits_raw is not None and edits_raw >= 0.0)
                else running_log_edits_med
            )
            bytes_raw = _clean_float(r.get("wiki_bytes_pre"), None)
            log_wiki_bytes_pre = (
                math.log1p(bytes_raw)
                if (bytes_raw is not None and bytes_raw >= 0.0)
                else running_log_bytes_med
            )
            trouble_cnt_raw = _clean_float(r.get("trouble_nlp_count"), None)
            trouble_nlp_count = (
                float(trouble_cnt_raw)
                if (trouble_cnt_raw is not None and trouble_cnt_raw >= 0.0)
                else running_trouble_cnt_med
            )
            has_trouble_raw = _clean_float(r.get("has_trouble_nlp"), None)
            has_trouble_nlp = (
                (1.0 if has_trouble_raw > 0.0 else 0.0)
                if has_trouble_raw is not None
                else running_has_trouble_med
            )

            out_rows.append(
                {
                    "movie_id": mid,
                    "title": r["title"],
                    "release_date": rel_date,
                    "source": r.get("source", ""),
                    "final_rt_score": r.get("final_rt_score", np.nan),
                    "director": director,
                    "writer": writer,
                    "lead_actor": lead_actor,
                    "producer": producer,
                    "studio": studio,
                    "primary_genre": genre,
                    "mpaa_rating": mpaa,
                    "release_window": window,
                    "director_eb_score": dir_eb,
                    "director_has_history": dir_hist,
                    "director_eb_precision": dir_prec,
                    "writer_eb_score": writer_eb,
                    "writer_has_history": writer_hist,
                    "lead_actor_eb_score": actor_eb,
                    "lead_actor_has_history": actor_hist,
                    "producer_eb_score": producer_eb,
                    "producer_has_history": producer_hist,
                    "studio_eb_score": stu_eb,
                    "studio_eb_precision": stu_prec,
                    "genre_eb_score": gen_eb,
                    "mpaa_eb_score": mpaa_eb,
                    "window_eb_score": win_eb,
                    "franchise_eb_score": fra_eb,
                    "prev_installment_rt_score": prev_rt,
                    "has_prev_installment": has_prev,
                    "is_sequel": float(is_seq),
                    "is_franchise": float(is_fra),
                    "is_festival_premiere": float(is_fest),
                    "is_awards_q4": 1.0 if window == "awards_q4" else 0.0,
                    "is_dump_window": 1.0 if window == "dump_window" else 0.0,
                    "log_budget": log_budget,
                    "has_budget": has_budget,
                    "runtime_norm": (runtime - 110.0) / 25.0,
                    "log_wiki_views_7d": log_w,
                    "wiki_momentum": w_mom,
                    "hype_base_divergence": divergence,
                    "log_wiki_edits_30d": log_wiki_edits_30d,
                    "log_wiki_bytes_pre": log_wiki_bytes_pre,
                    "has_trouble_nlp": has_trouble_nlp,
                    "trouble_nlp_count": trouble_nlp_count,
                    "global_prior_mean": prior_mean,
                }
            )

        # Update sufficient statistics AFTER the entire release_date batch has been scored
        for _, r in batch.iterrows():
            budget_raw = _clean_float(r.get("budget_usd"), None)
            if budget_raw is not None and budget_raw > 0.0:
                budget_logs_seen.append(math.log1p(budget_raw / 1e6))

            edits_raw = _clean_float(r.get("wiki_edits_30d"), None)
            if edits_raw is not None and edits_raw >= 0.0:
                wiki_edits_logs_seen.append(math.log1p(edits_raw))

            bytes_raw = _clean_float(r.get("wiki_bytes_pre"), None)
            if bytes_raw is not None and bytes_raw >= 0.0:
                wiki_bytes_logs_seen.append(math.log1p(bytes_raw))

            trouble_cnt_raw = _clean_float(r.get("trouble_nlp_count"), None)
            if trouble_cnt_raw is not None and trouble_cnt_raw >= 0.0:
                trouble_cnt_seen.append(float(trouble_cnt_raw))

            has_trouble_raw = _clean_float(r.get("has_trouble_nlp"), None)
            if has_trouble_raw is not None:
                has_trouble_seen.append(1.0 if has_trouble_raw > 0.0 else 0.0)

            if r["movie_id"] in pv_stats:
                wiki_vals_seen.append(pv_stats[r["movie_id"]][0])

            score = r.get("final_rt_score")
            if pd.isna(score):
                continue
            y = float(score)
            glob_sum += y
            glob_n += 1
            director = _clean_str(r.get("director"), "Unknown")
            writer = _clean_str(r.get("writer"), "Unknown")
            lead_actor = _clean_str(r.get("lead_actor"), "Unknown")
            producer = _clean_str(r.get("producer"), "Unknown")
            studio = _clean_str(r.get("studio"), "Indie/Other")
            genre = _clean_str(r.get("primary_genre"), "Drama")
            mpaa = _clean_str(r.get("mpaa_rating"), "Unknown")
            window = _clean_str(r.get("release_window"), "spring_oct")
            is_fra = int(_clean_flag(r.get("is_franchise")))

            if director.lower() != "unknown":
                cur = dir_stats.setdefault(director, [0.0, 0.0])
                cur[0] += y
                cur[1] += 1.0
            if writer.lower() != "unknown":
                cur = writer_stats.setdefault(writer, [0.0, 0.0])
                cur[0] += y
                cur[1] += 1.0
            if lead_actor.lower() != "unknown":
                cur = actor_stats.setdefault(lead_actor, [0.0, 0.0])
                cur[0] += y
                cur[1] += 1.0
            if producer.lower() != "unknown":
                cur = producer_stats.setdefault(producer, [0.0, 0.0])
                cur[0] += y
                cur[1] += 1.0
            if mpaa.lower() != "unknown":
                cur = mpaa_stats.setdefault(mpaa, [0.0, 0.0])
                cur[0] += y
                cur[1] += 1.0
            for dct, key in (
                (stu_stats, studio),
                (gen_stats, genre),
                (win_stats, window),
                (fra_stats, is_fra),
            ):
                cur = dct.setdefault(key, [0.0, 0.0])
                cur[0] += y
                cur[1] += 1.0

    return pd.DataFrame(out_rows)
