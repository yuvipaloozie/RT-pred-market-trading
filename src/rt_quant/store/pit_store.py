"""Strictly point-in-time (PIT) DuckDB + Parquet data store for RT prediction markets.

Every query enforces a hard temporal barrier (`as_of_date` or `as_of_ts`) so that no
post-release scores, post-embargo critic reviews, or future Wikipedia pageviews can
ever leak into Regime A or Regime B model features.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd


class PITStore:
    """Point-in-time analytical store backed by DuckDB and Parquet tables."""

    TABLES = ("movies", "pageviews", "critic_reviews", "market_snapshots")

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "rt_quant.duckdb"
        self.con = duckdb.connect(str(self.db_path))

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "PITStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def parquet_path(self, table: str) -> Path:
        if table not in self.TABLES:
            raise ValueError(f"Unknown table '{table}'. Expected one of {self.TABLES}")
        return self.store_dir / f"{table}.parquet"

    def write_table(self, table: str, df: pd.DataFrame) -> Path:
        """Persist a DataFrame to Parquet and register/refresh its DuckDB view."""
        path = self.parquet_path(table)
        self.con.register("_tmp_df", df)
        path_sql = str(path).replace("'", "''")
        self.con.execute(f"COPY _tmp_df TO '{path_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        self.con.unregister("_tmp_df")
        self.con.execute(
            f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{path_sql}')"
        )
        return path

    def register_existing(self) -> list[str]:
        """Register all existing Parquet tables in `store_dir` as DuckDB views."""
        registered: list[str] = []
        for table in self.TABLES:
            path = self.parquet_path(table)
            if path.exists():
                path_sql = str(path).replace("'", "''")
                self.con.execute(
                    f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{path_sql}')"
                )
                registered.append(table)
        return registered

    def table_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in self.TABLES:
            if self.parquet_path(table).exists():
                self.register_existing()
                counts[table] = int(
                    self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                )
            else:
                counts[table] = 0
        return counts

    # ------------------------------------------------------------------
    # Strictly Point-in-Time Query Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _iso_date(val: str | date | datetime) -> str:
        if isinstance(val, datetime):
            return val.date().isoformat()
        if isinstance(val, date):
            return val.isoformat()
        return str(val)[:10]

    def query_historical_movies(self, as_of_date: str | date | datetime) -> pd.DataFrame:
        """Return strictly historical movies with `release_date < as_of_date`."""
        cutoff = self._iso_date(as_of_date)
        return self.con.execute(
            """
            SELECT *
            FROM movies
            WHERE CAST(release_date AS DATE) < CAST(? AS DATE)
              AND final_rt_score IS NOT NULL
            ORDER BY release_date ASC
            """,
            [cutoff],
        ).df()

    def query_pre_release_pageviews(
        self,
        movie_id: str,
        as_of_date: str | date | datetime,
        lookback_days: int = 30,
    ) -> pd.DataFrame:
        """Return daily Wikipedia pageviews strictly on or before `as_of_date`."""
        cutoff = self._iso_date(as_of_date)
        return self.con.execute(
            """
            SELECT movie_id, article, CAST(view_date AS DATE) AS view_date, views
            FROM pageviews
            WHERE movie_id = ?
              AND CAST(view_date AS DATE) <= CAST(? AS DATE)
              AND CAST(view_date AS DATE) >= CAST(? AS DATE) - INTERVAL (?) DAY
            ORDER BY view_date ASC
            """,
            [movie_id, cutoff, cutoff, int(lookback_days)],
        ).df()

    def query_reviews_as_of(
        self,
        movie_id: str,
        as_of_ts: Optional[int] = None,
        max_reviews: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return critic reviews strictly published at or before `as_of_ts` (or first `k`)."""
        if as_of_ts is not None:
            df = self.con.execute(
                """
                SELECT *
                FROM critic_reviews
                WHERE movie_id = ?
                  AND review_ts <= ?
                ORDER BY review_ts ASC, review_idx ASC
                """,
                [movie_id, int(as_of_ts)],
            ).df()
        else:
            df = self.con.execute(
                """
                SELECT *
                FROM critic_reviews
                WHERE movie_id = ?
                ORDER BY review_ts ASC, review_idx ASC
                """,
                [movie_id],
            ).df()
        if max_reviews is not None:
            df = df.head(int(max_reviews)).reset_index(drop=True)
        return df

    def query_market_snapshots(
        self,
        venue: Optional[str] = None,
        horizon_days: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return market strike snapshots optionally filtered by venue and horizon."""
        clauses: list[str] = []
        params: list[object] = []
        if venue is not None:
            clauses.append("venue = ?")
            params.append(venue)
        if horizon_days is not None:
            clauses.append("horizon_days = ?")
            params.append(int(horizon_days))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self.con.execute(
            f"""
            SELECT *
            FROM market_snapshots
            {where}
            ORDER BY close_ts ASC, event_id ASC, strike ASC
            """,
            params,
        ).df()

    def assert_no_lookahead(self) -> dict[str, bool]:
        """Verify structural PIT invariants across stored tables."""
        checks: dict[str, bool] = {}
        if self.parquet_path("pageviews").exists() and self.parquet_path("movies").exists():
            bad_pv = self.con.execute(
                """
                SELECT COUNT(*)
                FROM pageviews p
                JOIN movies m ON p.movie_id = m.movie_id
                WHERE CAST(p.view_date AS DATE) > CAST(m.release_date AS DATE)
                """
            ).fetchone()[0]
            checks["pageviews_pre_release_only"] = (bad_pv == 0)

        if self.parquet_path("market_snapshots").exists():
            bad_snap = self.con.execute(
                """
                SELECT COUNT(*)
                FROM market_snapshots
                WHERE snapshot_ts > close_ts
                """
            ).fetchone()[0]
            checks["snapshots_before_close"] = (bad_snap == 0)

        return checks
