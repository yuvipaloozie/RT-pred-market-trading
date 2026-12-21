"""Phase 2b Promoted Base-Rate v2 Feature Pipeline & Sparse Logit Model.

Productionized from Phase 2b R&D (`notebooks/phase2b_baserate_v2_research.ipynb`):
  - Strictly PIT expanding-window Craft EB (DP, Editor, Composer, ProdCo)
  - Frozen T-14d Wikipedia Production / Release-Delay / Source-Material Prestige
  - Strictly PIT Reddit r/movies (< T-7d) & YouTube Trailer Transcript (<= T-7d) NLP
  - Strictly PIT Cinephile vs. Mainstream Spread
  - Pickle-safe `ElasticNetLogitPrior` for the v2 Super-Stack
  - Live pre-release Wikipedia enrichment for upcoming unreleased Kalshi movies
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping, Optional

import duckdb
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from rt_quant.features.eb_features import FEATURE_COLUMNS
from rt_quant.models.prior import BetaScoreDist, beta_from_mean_std

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "RTPredMarketLive/2.0 (https://github.com/rt-pred-market-trading; research@rtquant.org)"

CRAFT_NUM_COLS = [
    "dp_eb_score",
    "dp_has_history",
    "editor_eb_score",
    "editor_has_history",
    "composer_eb_score",
    "composer_has_history",
    "prod_co_eb_score",
    "craft_team_eb_score",
    "craft_known_count",
]

WIKI_T14_NUM_COLS = [
    "t14_delay_count",
    "t14_was_delayed",
    "t14_moved_up",
    "t14_has_reshoots",
    "t14_has_churn",
    "t14_has_strike_impact",
    "t14_prod_trouble_score",
    "t14_is_literary_adapt",
    "t14_is_stage_adapt",
    "t14_is_biopic_true",
    "t14_is_comic_game_ip",
    "t14_has_prestige_pedigree",
    "t14_source_prestige_score",
    "t14_log_prod_bytes",
    "wd_has_based_on",
]

REDDIT_STRUCT_COLS = [
    "reddit_upvote_ratio_pit",
    "reddit_log_score_pit",
    "reddit_log_comments_pit",
    "reddit_net_sentiment_pit",
    "reddit_cgi_skepticism_pit",
    "reddit_writing_skepticism_pit",
    "reddit_director_hype_pit",
]

YT_STRUCT_COLS = [
    "yt_cliche_rate_pit",
    "yt_unique_word_ratio_pit",
    "yt_words_per_sec_pit",
    "yt_exclaim_rate_pit",
    "yt_question_rate_pit",
]

CINEPHILE_COLS = [
    "is_prestige_distributor",
    "trailer_lead_days_pit",
    "trailer_duration_sec_pit",
    "cinephile_index_pit",
    "mainstream_hype_index_pit",
    "cinephile_mainstream_spread_pit",
    "reddit_vs_wiki_attention_pit",
]

V2_FEATURE_COLUMNS = (
    list(FEATURE_COLUMNS)
    + CRAFT_NUM_COLS
    + WIKI_T14_NUM_COLS
    + REDDIT_STRUCT_COLS
    + YT_STRUCT_COLS
    + CINEPHILE_COLS
)

PRESTIGE_STUDIOS = (
    "a24", "neon", "searchlight", "focus features", "sony pictures classics",
    "mubi", "ifc", "bleecker street", "janus", "sideshow", "annapurna",
    "amazon mgm", "apple",
)

NEUTRAL_DEFAULTS = {
    "reddit_upvote_ratio_pit": 0.78,
    "reddit_log_score_pit": 5.5,
    "reddit_log_comments_pit": 4.5,
    "reddit_net_sentiment_pit": 0.03,
    "reddit_cgi_skepticism_pit": 0.01,
    "reddit_writing_skepticism_pit": 0.025,
    "reddit_director_hype_pit": 0.04,
    "yt_cliche_rate_pit": 0.10,
    "yt_unique_word_ratio_pit": 0.62,
    "yt_words_per_sec_pit": 1.48,
    "yt_exclaim_rate_pit": 1.70,
    "yt_question_rate_pit": 2.60,
    "trailer_lead_days_pit": 90.0,
    "trailer_duration_sec_pit": 145.0,
}


class ElasticNetLogitPrior:
    """Pickle-safe L1+L2 sparse linear distributional prior on logit-RT."""

    def __init__(
        self,
        feature_cols: list[str] = V2_FEATURE_COLUMNS,
        alpha: float = 0.05,
        l1_ratio: float = 0.30,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.random_state = int(random_state)
        self.scaler = StandardScaler()
        self.model = ElasticNet(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            max_iter=2000,
            random_state=self.random_state,
        )
        self.std_score_: float = 19.0
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "ElasticNetLogitPrior":
        valid = train_df.dropna(subset=["final_rt_score"]).copy()
        X = np.nan_to_num(valid[self.feature_cols].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        Xs = np.clip(self.scaler.fit_transform(X), -4.0, 4.0)
        y = valid["final_rt_score"].to_numpy(dtype=float)
        p = np.clip(y / 100.0, 0.03, 0.97)
        z = np.log(p / (1.0 - p))
        self.model.fit(Xs, z)
        pred_s = 100.0 / (1.0 + np.exp(-np.clip(self.model.predict(Xs), -6.0, 6.0)))
        df_inf = math.sqrt(len(y) / max(1.0, len(y) - len(self.feature_cols) - 1.0))
        self.std_score_ = float(np.clip(np.std(y - pred_s) * df_inf, 12.0, 26.0))
        self.is_fitted_ = True
        return self

    def predict_dist(self, row: pd.Series | Mapping) -> BetaScoreDist:
        if not self.is_fitted_:
            raise RuntimeError("ElasticNetLogitPrior must be fitted before prediction.")
        vals = []
        for c in self.feature_cols:
            v = row.get(c, 0.0)
            try:
                f = float(v)
                vals.append(f if math.isfinite(f) else 0.0)
            except (TypeError, ValueError):
                vals.append(0.0)
        x = np.clip(self.scaler.transform(np.asarray([vals], dtype=float)), -4.0, 4.0)
        mu = float(100.0 / (1.0 + np.exp(-np.clip(self.model.predict(x)[0], -6.0, 6.0))))
        return beta_from_mean_std(mu, self.std_score_, min_conc=2.5, max_conc=25.0)


def _compute_eb_col(df: pd.DataFrame, col: str, m_strength: float, prefix: str) -> pd.DataFrame:
    work = df[["movie_id", "release_date", col, "final_rt_score"]].copy()
    work["release_date"] = work["release_date"].astype(str).str.slice(0, 10)
    work = work.sort_values(["release_date", "movie_id"]).reset_index(drop=True)

    g_sum, g_cnt = 0.0, 0
    stats_map: dict[str, list[float]] = {}
    rows = []
    for _, grp in work.groupby("release_date", sort=True):
        g_mean = (g_sum / g_cnt) if g_cnt > 0 else 65.0
        for _, r in grp.iterrows():
            raw = r[col]
            key = "Unknown" if (raw is None or pd.isna(raw) or str(raw).strip() in ("", "Unknown", "nan", "None")) else str(raw).strip()
            if key == "Unknown":
                rows.append((r["movie_id"], g_mean, 0.0))
            else:
                s, c = stats_map.get(key, [0.0, 0])
                rows.append((r["movie_id"], (s + m_strength * g_mean) / (c + m_strength), 1.0 if c > 0 else 0.0))
        for _, r in grp.iterrows():
            y = r["final_rt_score"]
            if y is None or pd.isna(y):
                continue
            yf = float(y)
            g_sum += yf
            g_cnt += 1
            raw = r[col]
            key = "Unknown" if (raw is None or pd.isna(raw) or str(raw).strip() in ("", "Unknown", "nan", "None")) else str(raw).strip()
            if key != "Unknown":
                if key not in stats_map:
                    stats_map[key] = [0.0, 0]
                stats_map[key][0] += yf
                stats_map[key][1] += 1
    return pd.DataFrame(rows, columns=["movie_id", f"{prefix}_eb_score", f"{prefix}_has_history"])


def _expanding_zscore(series: pd.Series, dates: pd.Series) -> np.ndarray:
    vals = series.fillna(0.0).to_numpy(dtype=float)
    out = np.zeros(len(vals), dtype=float)
    s1, s2, n = 0.0, 0.0, 0
    df_tmp = pd.DataFrame({"d": dates.astype(str).to_numpy(), "i": np.arange(len(vals))})
    for _, grp in df_tmp.groupby("d", sort=True):
        idxs = grp["i"].to_numpy()
        if n >= 20:
            mu = s1 / n
            sd = math.sqrt(max(s2 / n - mu * mu, 1e-6))
            out[idxs] = np.clip((vals[idxs] - mu) / sd, -4.0, 4.0)
        for i in idxs:
            v = vals[i]
            s1 += v
            s2 += v * v
            n += 1
    return out


def load_phase2b_enriched_features(
    feat_df: pd.DataFrame,
    phase2b_dir: Path,
    pit_store_dir: Path,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """Attach strictly PIT Phase 2b features to `feat_df` (both training & live rows).

    Returns `(enriched_df, z_stats)` where `z_stats` stores `(mean, std)` of base
    indices for deterministic live scoring.
    """
    con = duckdb.connect()
    p_s3 = phase2b_dir / "sprint3_features.parquet"
    if p_s3.exists():
        # Fast path: reuse pre-audited Phase 2b historical feature columns by movie_id
        s3 = con.execute(f"SELECT * FROM read_parquet('{p_s3.as_posix()}')").fetchdf()
        con.close()
        extra_cols = [
            "dp_final", "editor_final", "composer_final", "prod_co_final",
            "t14_delay_count", "t14_was_delayed", "t14_moved_up",
            "t14_has_reshoots", "t14_has_churn", "t14_has_strike_impact",
            "t14_prod_trouble_score", "t14_is_literary_adapt", "t14_is_stage_adapt",
            "t14_is_biopic_true", "t14_is_comic_game_ip", "t14_has_prestige_pedigree",
            "t14_source_prestige_score", "t14_log_prod_bytes", "wd_has_based_on",
        ] + REDDIT_STRUCT_COLS + YT_STRUCT_COLS + [
            "trailer_lead_days_pit", "trailer_duration_sec_pit",
        ]
        avail = [c for c in extra_cols if c in s3.columns]
        # Avoid column collisions if live rows already carry some v2 fields
        df = feat_df.copy()
        s3_map = s3[["movie_id"] + avail].drop_duplicates("movie_id")
        for c in avail:
            m = dict(zip(s3_map["movie_id"], s3_map[c]))
            if c in df.columns:
                df[c] = df[c].combine_first(df["movie_id"].map(m))
            else:
                df[c] = df["movie_id"].map(m)
    else:
        con.close()
        df = feat_df.copy()

    # Fill defaults for any columns not populated
    for c in ("dp_final", "editor_final", "composer_final", "prod_co_final"):
        if c not in df.columns:
            df[c] = "Unknown"
        df[c] = df[c].fillna("Unknown").astype(str)

    for c in WIKI_T14_NUM_COLS:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0).astype(float)

    for c, fb in NEUTRAL_DEFAULTS.items():
        if c not in df.columns:
            df[c] = fb
        df[c] = df[c].fillna(fb).astype(float)

    # Strictly PIT expanding-window Craft EB across historical + live rows
    df = df.sort_values(["release_date", "movie_id"]).reset_index(drop=True)
    for col, m_str, pfx in [
        ("dp_final", 3.0, "dp"),
        ("editor_final", 3.0, "editor"),
        ("composer_final", 3.0, "composer"),
        ("prod_co_final", 4.0, "prod_co"),
    ]:
        eb = _compute_eb_col(df, col, m_str, pfx)
        df = df.drop(columns=[c for c in (f"{pfx}_eb_score", f"{pfx}_has_history") if c in df.columns])
        df = df.merge(eb, on="movie_id", how="left")

    df["craft_team_eb_score"] = (df["dp_eb_score"] + df["editor_eb_score"] + df["composer_eb_score"]) / 3.0
    df["craft_known_count"] = df["dp_has_history"] + df["editor_has_history"] + df["composer_has_history"]

    studio_l = df["studio"].fillna("").astype(str).str.lower()
    prod_l = df["prod_co_final"].fillna("").astype(str).str.lower()
    df["is_prestige_distributor"] = [
        1.0 if any(p in s or p in pr for p in PRESTIGE_STUDIOS) else 0.0
        for s, pr in zip(studio_l, prod_l)
    ]

    d = df["release_date"]
    z_fest = _expanding_zscore(df["is_festival_premiere"], d)
    z_prest = _expanding_zscore(df["is_prestige_distributor"], d)
    z_t14_ped = _expanding_zscore(df["t14_has_prestige_pedigree"], d)
    z_t14_src = _expanding_zscore(df["t14_source_prestige_score"], d)
    z_dir = _expanding_zscore(df["director_eb_score"], d)
    z_craft = _expanding_zscore(df["craft_team_eb_score"], d)
    z_rd_up = _expanding_zscore(df["reddit_upvote_ratio_pit"], d)
    df["cinephile_index_pit"] = (z_fest + z_prest + z_t14_ped + z_t14_src + z_dir + z_craft + z_rd_up) / 7.0

    z_wk_v = _expanding_zscore(df["log_wiki_views_7d"], d)
    z_wk_m = _expanding_zscore(df["wiki_momentum"], d)
    z_bud = _expanding_zscore(df["log_budget"], d)
    z_fran = _expanding_zscore(df["is_franchise"], d)
    z_seq = _expanding_zscore(df["is_sequel"], d)
    z_ip = _expanding_zscore(df["t14_is_comic_game_ip"], d)
    df["mainstream_hype_index_pit"] = (z_wk_v + z_wk_m + z_bud + z_fran + z_seq + z_ip) / 6.0
    df["cinephile_mainstream_spread_pit"] = df["cinephile_index_pit"] - df["mainstream_hype_index_pit"]

    z_rd_sc = _expanding_zscore(df["reddit_log_score_pit"], d)
    df["reddit_vs_wiki_attention_pit"] = z_rd_sc - z_wk_v

    return df, {}


def _extract_infobox_person(wikitext: str, field: str) -> str:
    m = re.search(
        rf"^\s*\|\s*{re.escape(field)}\s*=\s*(.*?)(?=\n\s*\|\s*[a-zA-Z0-9_ ]+\s*=|\n\s*\}}\}}|\Z)",
        wikitext,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if not m:
        return "Unknown"
    blk = re.sub(r"<!--.*?-->|<ref[^>]*>.*?</ref>|<ref[^/]*/>", " ", m.group(1), flags=re.IGNORECASE | re.DOTALL)
    blk = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", blk)
    blk = re.sub(r"\[\[([^\]]+)\]\]", r"\1", blk)
    blk = re.sub(r"\{\{[^}]*\}\}", "\n", blk)
    for line in re.split(r"[\n,*•;/]|<br\s*/?>", blk):
        cand = re.sub(r"\s+", " ", line).strip(" |[]{}'\"")
        if len(cand) >= 3 and any(ch.isalpha() for ch in cand) and not cand.lower().startswith(("http", "plainlist", "ubl")):
            return cand[:64]
    return "Unknown"


def fetch_live_v2_enrichment(movie_title: str, release_date: Optional[str] = None, timeout: float = 4.0) -> dict[str, Any]:
    """Live strictly-PIT Wikipedia enrichment for an upcoming unreleased film."""
    out: dict[str, Any] = {
        "dp_final": "Unknown",
        "editor_final": "Unknown",
        "composer_final": "Unknown",
        "prod_co_final": "Unknown",
    }
    try:
        yr = (release_date or "")[:4]
        q = f"{movie_title} {yr} film".strip() if yr.isdigit() else f"{movie_title} film"
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        r = sess.get(
            WIKI_API,
            params={"action": "query", "list": "search", "srsearch": q, "srlimit": 1, "format": "json"},
            timeout=timeout,
        )
        hits = r.json().get("query", {}).get("search", []) if r.status_code == 200 else []
        if not hits:
            return out
        title = hits[0]["title"]
        r2 = sess.get(
            WIKI_API,
            params={
                "action": "query", "prop": "revisions", "titles": title,
                "rvprop": "content", "rvslots": "main", "rvlimit": 1,
                "redirects": 1, "format": "json", "formatversion": 2,
            },
            timeout=timeout,
        )
        pages = r2.json().get("query", {}).get("pages", []) if r2.status_code == 200 else []
        revs = pages[0].get("revisions", []) if pages else []
        wt = revs[0].get("slots", {}).get("main", {}).get("content", "") if revs else ""
        if not wt:
            return out

        out["dp_final"] = _extract_infobox_person(wt, "cinematography")
        out["editor_final"] = _extract_infobox_person(wt, "editing")
        out["composer_final"] = _extract_infobox_person(wt, "music")
        out["prod_co_final"] = _extract_infobox_person(wt, "studio")

        prod_m = re.search(r"==\s*Production\s*==(.*?)(?=\n==\s*[^=]|\Z)", wt, flags=re.IGNORECASE | re.DOTALL)
        prod_txt = prod_m.group(1) if prod_m else ""
        rel_m = re.search(r"==\s*Release\s*==(.*?)(?=\n==\s*[^=]|\Z)", wt, flags=re.IGNORECASE | re.DOTALL)
        rel_txt = rel_m.group(1) if rel_m else ""
        lead_txt = wt.split("\n==")[0]
        scan_txt = f"{lead_txt}\n{prod_txt}\n{rel_txt}"

        delays = len(re.findall(r"\b(?:originally\s+scheduled|delayed\s+from|pushed\s+back|postponed|rescheduled|shelved)\b", scan_txt, flags=re.IGNORECASE))
        moved_up = 1.0 if re.search(r"\b(?:moved\s+up|advanced\s+from)\b", scan_txt, flags=re.IGNORECASE) else 0.0
        reshoots = 1.0 if re.search(r"\b(?:reshoots?|additional\s+photography|pick-?ups)\b", prod_txt, flags=re.IGNORECASE) else 0.0
        churn = 1.0 if re.search(r"\b(?:creative\s+differences|replaced|exited|departed|stepped\s+down|dropped\s+out|rewrites|development\s+hell)\b", prod_txt, flags=re.IGNORECASE) else 0.0
        strike = 1.0 if re.search(r"\b(?:WGA|SAG-AFTRA|writers.?\s+strike|actors.?\s+strike|COVID-19\s+pandemic)\b", scan_txt, flags=re.IGNORECASE) else 0.0

        lit = 1.0 if re.search(r"\b(?:novel|memoir|short\s+story|Pulitzer|Booker|bestseller)\b", lead_txt + "\n" + prod_txt, flags=re.IGNORECASE) else 0.0
        stage = 1.0 if re.search(r"\b(?:stage\s+play|Broadway|stage\s+musical|opera)\b", lead_txt + "\n" + prod_txt, flags=re.IGNORECASE) else 0.0
        biopic = 1.0 if re.search(r"\b(?:biographical|biopic|true\s+story|based\s+on\s+the\s+life)\b", lead_txt, flags=re.IGNORECASE) else 0.0
        comic_ip = 1.0 if re.search(r"\b(?:comic\s+book|Marvel|DC\s+Comics|video\s+game|board\s+game|theme\s+park|manga)\b", lead_txt, flags=re.IGNORECASE) else 0.0
        prestige = 1.0 if re.search(r"\b(?:Academy\s+Award|Oscar-winning|Cannes|Sundance|Venice\s+Film\s+Festival|TIFF|A24|Neon|Searchlight|Focus\s+Features)\b", scan_txt, flags=re.IGNORECASE) else 0.0
        based_on = 1.0 if re.search(r"^\s*\|\s*based_on\s*=\s*\S+", wt, flags=re.IGNORECASE | re.MULTILINE) else 0.0

        out.update({
            "t14_delay_count": float(delays),
            "t14_was_delayed": 1.0 if delays >= 1 else 0.0,
            "t14_moved_up": moved_up,
            "t14_has_reshoots": reshoots,
            "t14_has_churn": churn,
            "t14_has_strike_impact": strike,
            "t14_prod_trouble_score": float(2.0 * churn + 1.5 * reshoots + 1.0 * min(delays, 3)),
            "t14_is_literary_adapt": lit,
            "t14_is_stage_adapt": stage,
            "t14_is_biopic_true": biopic,
            "t14_is_comic_game_ip": comic_ip,
            "t14_has_prestige_pedigree": prestige,
            "t14_source_prestige_score": float(1.5 * lit + 1.5 * stage + 1.0 * biopic + 1.0 * prestige - 1.0 * comic_ip),
            "t14_log_prod_bytes": float(math.log1p(len(prod_txt))),
            "wd_has_based_on": based_on,
        })
    except Exception:
        pass
    return out
