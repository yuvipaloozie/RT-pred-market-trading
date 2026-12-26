"""Lightweight zero-dependency HTTP JSON API serving PaperLedger and PIT historical trades.

Endpoints:
  GET  /api/exits
  GET  /api/risk
  GET  /api/tearsheets
  GET  /api/health
  GET  /api/four
  GET  /api/prospective
  POST /api/prospective/scan
  GET  /api/forward
  GET  /api/research
  GET  /api/variants
  GET  /api/veto
  GET  /api/sizing
  GET  /api/dynamic
  GET  /api/overlays
  GET  /api/early
  GET  /api/overview
  GET  /api/paper-orders
  GET  /api/historical-trades
  GET  /api/candles?event_id=<EVENT>&ticker=<TICKER>
  POST /api/scan
  GET  /api/scan-status
  POST /api/settle
"""

from __future__ import annotations

import json
import math
import threading
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from rt_quant.execution.paper_ledger import DEFAULT_LEDGER_PATH, PaperLedger
from rt_quant.execution.scanner import run_live_scan

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import four_ledger

import prospective_ledger

_PAPER_LOCK = threading.Lock()
_PAPER_JOB = dict(state="idle", error=None, started_at=None, finished_at=None)


def _run_prospective():
    error = None
    try:
        from three_scanner import scan
        scan()
    except OSError as exc:
        error = f"Live data unavailable ({type(exc).__name__}). Check connectivity and retry."
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    with _PAPER_LOCK:
        _PAPER_JOB.update(state="error" if error else "success", error=error,
                          finished_at=int(time.time()))


def _paper_status(start=False):
    with _PAPER_LOCK:
        if start and _PAPER_JOB["state"] != "running":
            _PAPER_JOB.update(state="running", error=None, started_at=int(time.time()), finished_at=None)
            threading.Thread(target=_run_prospective, name="prospective-paper-scan").start()
        return _PAPER_JOB.copy()


FORWARD_PATH = ROOT / "data" / "phase6_forward.json"
PHASE6_PATH = ROOT / "data" / "phase6.json"
VARIANTS_PATH = ROOT / "data" / "variants.json"
CANDLES_PATH = ROOT / "data" / "kalshi_rt_candles.jsonl"
LEDGER_PATH = ROOT / DEFAULT_LEDGER_PATH

_SCAN_LOCK = threading.Lock()
_JOB_LOCK = threading.Lock()
_SCAN_JOB: dict[str, Any] = {"status": "idle"}
_CANDLE_INDEX: Optional[dict[str, list[dict[str, Any]]]] = None
_CANDLE_LOCK = threading.Lock()


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if hasattr(v, "item"):
        try:
            return _clean_val(v.item())
        except Exception:
            pass
    return v


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    recs = df.to_dict(orient="records")
    return [{k: _clean_val(v) for k, v in r.items()} for r in recs]


def _load_candle_index() -> dict[str, list[dict[str, Any]]]:
    """Load and index kalshi_rt_candles.jsonl by event_ticker once in memory."""
    global _CANDLE_INDEX
    if _CANDLE_INDEX is not None:
        return _CANDLE_INDEX
    with _CANDLE_LOCK:
        if _CANDLE_INDEX is not None:
            return _CANDLE_INDEX
        idx: dict[str, list[dict[str, Any]]] = {}
        for path in (CANDLES_PATH, CANDLES_PATH.with_name("phase6_extra_candles.jsonl")):
            if not path.is_file():
                continue
            with open(path, "r", encoding="utf-8-sig") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    ev = str(rec.get("event_ticker") or "")
                    if not ev:
                        continue
                    markets = idx.setdefault(ev, [])
                    if not any(m["ticker"] == rec.get("ticker") for m in markets):
                        markets.append(rec)
        _CANDLE_INDEX = idx
        return idx


def _build_overview() -> dict[str, Any]:
    with _SCAN_LOCK, PaperLedger(LEDGER_PATH) as ledger:
        portfolio = ledger.get_portfolio_summary("S3_PURE_2STRIKE")
        sleeves = {
            "S3_PURE_2STRIKE": portfolio,
            "S3_PURE_1STRIKE": ledger.get_portfolio_summary("S3_PURE_1STRIKE"),
            "PORT_A_FILTERED_NO": ledger.get_portfolio_summary("PORT_A_FILTERED_NO"),
            "PORT_B_MARKET_CAL": ledger.get_portfolio_summary("PORT_B_MARKET_CAL"),
        }
        latest = ledger.con.execute(
            "SELECT scan_id, n_events, scanned_at FROM scan_runs ORDER BY scanned_at DESC LIMIT 1"
        ).fetchone()
        scan_id = latest[0] if latest and latest[1] and latest[0].startswith("p6_") else None

        snaps_df = (
            ledger.con.execute(
                "SELECT * FROM live_market_snapshots WHERE scan_id = ? ORDER BY days_to_close ASC, event_ticker ASC, strike ASC",
                [scan_id],
            ).df()
            if scan_id
            else pd.DataFrame()
        )
        embargo_df = ledger.con.execute("SELECT * FROM embargo_events").df()
        yt_df = ledger.con.execute(
            """
            SELECT * FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY event_ticker ORDER BY scanned_at DESC) AS rn
                FROM youtube_pit_snapshots
            ) WHERE rn = 1
            """
        ).df()
        orders_df = ledger.con.execute(
            """
            SELECT *
            FROM paper_orders
            WHERE cohort = 'phase6' AND status != 'VOID'
              AND COALESCE(sleeve_id, 'S3_PURE_2STRIKE') IN (
                'S3_PURE_2STRIKE', 'S3_PURE_1STRIKE', 'PORT_A_FILTERED_NO', 'PORT_B_MARKET_CAL'
              )
            ORDER BY created_at DESC
            """
        ).df()
        scans_df = ledger.con.execute("SELECT * FROM scan_runs ORDER BY scanned_at DESC LIMIT 20").df()

    emb_map = {str(r["event_ticker"]): r for r in _df_to_records(embargo_df)}
    yt_map = {str(r["event_ticker"]): r for r in _df_to_records(yt_df)}
    orders_by_event: dict[str, dict[str, list]] = {}
    for row in _df_to_records(orders_df):
        orders_by_event.setdefault(row["event_ticker"], {}).setdefault(row["sleeve_id"], []).append(row)

    upcoming_events: list[dict[str, Any]] = []
    if not snaps_df.empty:
        for ev_ticker, grp in snaps_df.groupby("event_ticker", sort=False):
            ev_key = str(ev_ticker)
            strikes = _df_to_records(grp)
            first = strikes[0]
            eligible_strikes = [s for s in strikes if s.get("s3_eligible")]
            best_sig = (
                max(
                    eligible_strikes,
                    key=lambda s: (s.get("taker_edge") or -9.0) / max((s.get("taker_cost") or 0.5) + (s.get("taker_fee") or 0.0), 0.01),
                )
                if eligible_strikes
                else None
            )
            emb = emb_map.get(ev_key) or {}
            yt = yt_map.get(ev_key)
            p_ens = first.get("p_ens_mean")
            mkt_m = first.get("mkt_implied_mean")
            upcoming_events.append(
                {
                    "event_ticker": ev_key,
                    "series_ticker": first.get("series_ticker"),
                    "movie_title": first.get("movie_title"),
                    "release_date": first.get("release_date"),
                    "close_ts": first.get("close_ts"),
                    "days_to_close": first.get("days_to_close"),
                    "embargo_status": emb.get("embargo_status") or first.get("embargo_status"),
                    "critic_review_count": int(emb.get("critic_review_count") or 0),
                    "rt_score_live": emb.get("rt_score_live"),
                    "is_festival_premiere": int(emb.get("is_festival_premiere") or 0),
                    "rt_url": emb.get("rt_url"),
                    "implied_shift_pts": emb.get("implied_shift_pts", 0.0),
                    "initial_implied_mean": emb.get("initial_implied_mean"),
                    "p_ens_mean": p_ens,
                    "p_ens_std": first.get("p_ens_std"),
                    "mkt_implied_mean": mkt_m,
                    "model_vs_mkt_pts": round(p_ens - mkt_m, 2) if (p_ens is not None and mkt_m is not None) else None,
                    "n_strikes": len(strikes),
                    "total_volume": round(sum(float(s.get("volume") or 0.0) for s in strikes), 1),
                    "best_signal": best_sig,
                    "orders_by_sleeve": orders_by_event.get(ev_key, {}),
                    "youtube": yt,
                    "strikes": strikes,
                }
            )
        upcoming_events.sort(
            key=lambda e: (
                e["days_to_close"] is None,
                e["days_to_close"] if e["days_to_close"] is not None else 9999,
            )
        )

    return {
        "portfolio": portfolio,
        "sleeves": sleeves,
        "upcoming_events": upcoming_events,
        "paper_orders": _df_to_records(orders_df),
        "recent_scans": _df_to_records(scans_df),
        "snapshot_at": _clean_val(latest[2]) if scan_id and not snaps_df.empty else None,
        "attempted_at": _clean_val(latest[2]) if latest else None,
    }


def _forward_report() -> dict[str, Any]:
    """Read the prospective report without connecting to either ledger."""
    if not FORWARD_PATH.is_file():
        return {"status": "missing"}
    report = json.loads(FORWARD_PATH.read_text(encoding="utf-8-sig"))
    if report.get("status") not in {"success", "failed", "empty", "running"}:
        raise ValueError("Unrecognized forward scan status")
    if not 0 <= report["completed"] <= report["opportunities"] or report["minimum_events"] <= 0:
        raise ValueError("Invalid forward event counts")
    return report


def _variants_report(study: str = "variants") -> dict[str, Any]:
    """Check independent account paths before displaying their comparison."""
    path = VARIANTS_PATH.with_name(f"{study}.json")
    if not path.is_file():
        return {"error": f"No replay has been published for {path.stem}."}
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    seen = set()
    daily = study in {"dynamic", "overlays", "early"}
    for row in report["results"]:
        key = row["strategy"] if daily else f"{row['horizon']}-{row['strategy']}"
        trades = report["trades"][key]
        if daily:
            outcomes = len({t["event_id"] for t in trades}) == row["films"]
        else:
            outcomes = sum(t["win"] for t in trades) == row["wins"]
        if key in seen or len(trades) != row["n_trades"] or not outcomes:
            return {"error": f"Trade counts do not reconcile for {key}."}
        seen.add(key)
        equity = report["capital"]
        for trade in trades:
            equity += trade["pnl"]
            if abs(equity - trade["equity"]) > 0.02:
                return {"error": f"Equity sequence does not reconcile for {key}."}
        if abs(equity - row["ending_equity"]) > 0.02:
            return {"error": f"Ending equity does not reconcile for {key}."}
    if study == "early":
        if seen != {"A2", "S3-NO", "Price", "T30", "T21"}:
            return {"error": "The YES overpricing study is incomplete."}
        previous = _variants_report("overlays")
        if previous.get("run_id") != report["overlay_run"] or previous.get("dynamic_run") != report["dynamic_run"]:
            return {"error": "The YES overpricing study needs the matching A2 replay."}
        for name in ("A2", "S3-NO"):
            if report["trades"][name] != previous["trades"][name]:
                return {"error": f"The {name} reference trades differ from the A2 replay."}
        return report
    if study == "overlays":
        if seen != {"A2", "Light", "Half", "Steps", "S3-NO", "S3-2"}:
            return {"error": "The A2 comparison is incomplete."}
        reference = json.loads(path.with_name("dynamic.json").read_text(encoding="utf-8-sig"))
        if report["dynamic_run"] != reference["run_id"]:
            return {"error": "The A2 comparison is from a different daily replay."}
        # A sizing overlay may change quantity but never the selected tickets.
        def tickets(book):
            return sorted((t["event_id"], t["ticker"], t["side"], t["entry_ts"]) for t in book)
        base = tickets(reference["trades"]["A2"])
        for name in ["A2", "Light", "Half", "Steps"]:
            if tickets(report["trades"][name]) != base:
                return {"error": f"{name} does not use the A2 contracts."}
        return report
    if study == "dynamic":
        if seen != {"A1", "A2", "S3-1", "S3-2", "S3-L"}:
            return {"error": "The daily strategy replay is incomplete."}
        coverage = report.get("coverage")
        if coverage:
            if coverage["after_films"] != report["opportunities"]:
                return {"error": "Coverage does not match the replay film count."}
            if {r["strategy"] for r in coverage["before_results"]} != seen:
                return {"error": "The earlier replay has different strategies."}
            periods = [row["month"] for row in coverage["months"]]
            if len(periods) != len(set(periods)):
                return {"error": "The coverage audit contains duplicate months."}
            entries: dict[str, set[str]] = {}
            for t in report["trades"]["S3-2"]:
                month = datetime.fromtimestamp(t["label_ts"], tz=timezone.utc).strftime("%Y-%m")
                entries.setdefault(month, set()).add(t["event_id"])
            for row in coverage["months"]:
                if row["entered"] != len(entries.get(row["month"], set())):
                    return {"error": f"S3-2 film counts do not match the ledger for {row['month']}."}
        return report
    horizons = {r["horizon"] for r in report["results"]}
    strategies = list("ABCD")
    if study == "veto":
        strategies = ["A", *(f"V{k}" for k in report["thresholds"])]
    if study == "sizing":
        strategies = ["A", "Light", "Half", "Steps", "FlatLight", "FlatHalf", "FlatSteps"]
        if report["veto_run"] != json.loads(path.with_name("veto.json").read_text(encoding="utf-8-sig"))["run_id"]:
            return {"error": "The sizing study uses an earlier veto run. Regenerate sizing.json."}
    if report["horizon"] not in horizons or seen != {f"{h}-{s}" for h in horizons for s in strategies}:
        return {"error": "The strategy replay is incomplete."}
    return report


def _phase6_report() -> dict[str, Any]:
    """Serve one coherent run. Never fall back to an unrelated historical strategy."""
    if not PHASE6_PATH.is_file():
        return {"error": "Run the Phase 6 replay to generate data/phase6.json."}
    run = json.loads(PHASE6_PATH.read_text(encoding="utf-8-sig"))
    capital, horizon = run["capital"], run["horizon"]
    trades = sorted(run["trades"], key=lambda t: t.get("label_ts", t["close_ts"]))
    primary = [r for r in run["results"] if r["strategy"] == "M3"
               and r["horizon"] == horizon and r["capital"] == capital]
    if not run["run_id"] or len(primary) != 1 or len(trades) != primary[0]["n_trades"]:
        return {"error": "Phase 6 run metadata does not match the trade ledger."}
    equity = capital
    for t in trades:
        equity += t["pnl"]
        if t["entry_ts"] > t["close_ts"] or abs(equity - t["equity"]) > 0.02:
            return {"error": "Phase 6 ledger failed timestamp or equity reconciliation."}
    if abs(equity - primary[0]["ending_equity"]) > 0.02 or sum(t["win"] for t in trades) != primary[0]["wins"]:
        return {"error": "Phase 6 outcomes do not reconcile with the primary summary."}
    return {**run, "primary": primary[0], "trades": trades}


def _build_candles_response(event_id: str, ticker: Optional[str] = None) -> dict[str, Any]:
    idx = _load_candle_index()
    markets = idx.get(event_id, [])
    if not markets:
        return {"event_id": event_id, "markets": []}

    out_markets: list[dict[str, Any]] = []
    for m in markets:
        mticker = str(m.get("ticker") or "")
        if ticker and mticker != ticker:
            continue
        series: list[dict[str, Any]] = []
        for c in m.get("candles") or []:
            ts = c.get("ts")
            if ts is None:
                continue
            bid = float(c["bid"]) if c.get("bid") not in (None, "") else None
            ask = float(c["ask"]) if c.get("ask") not in (None, "") else None
            close_p = float(c["c"]) if c.get("c") not in (None, "") else None
            mid = close_p
            if mid is None and bid is not None and ask is not None:
                mid = round(0.5 * (bid + ask), 4)
            if mid is None:
                continue
            series.append(
                {
                    "ts": int(ts),
                    "date": datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d"),
                    "close": round(mid, 4),
                    "bid": round(bid, 4) if bid is not None else None,
                    "ask": round(ask, 4) if ask is not None else None,
                    "vol": round(float(c.get("vol") or 0.0), 1),
                    "oi": round(float(c.get("oi") or 0.0), 1),
                }
            )
        if not series:
            continue
        series.sort(key=lambda x: x["ts"])
        out_markets.append(
            {
                "ticker": mticker,
                "title": m.get("title"),
                "subtitle": m.get("subtitle"),
                "strike": m.get("floor_strike"),
                "result": m.get("result"),
                "expiration_value": m.get("expiration_value"),
                "close_time": m.get("close_time"),
                "volume": m.get("volume"),
                "candles": series,
            }
        )

    out_markets.sort(key=lambda x: float(x["strike"]) if x.get("strike") is not None else 0.0)
    return {"event_id": event_id, "markets": out_markets}


def _scan_in_background() -> None:
    try:
        with _SCAN_LOCK:
            result = run_live_scan(ledger_path=LEDGER_PATH, skip_youtube=False)
        summary = {key: result[key] for key in ("scan_id", "n_events", "n_markets", "n_signals", "n_orders_logged")}
        summary["status"] = "complete"
    except Exception as exc:
        summary = {"status": "failed", "error": f"Paper scan failed ({type(exc).__name__})."}
        print(summary["error"], flush=True)
    with _JOB_LOCK:
        _SCAN_JOB.update(summary)


def _scan_status(start: bool = False) -> dict[str, Any]:
    """Coalesce repeated dashboard clicks while a long scan is running."""
    with _JOB_LOCK:
        if start and _SCAN_JOB["status"] != "running":
            _SCAN_JOB.clear()
            _SCAN_JOB["status"] = "running"
            threading.Thread(target=_scan_in_background, name="paper-scan").start()
        return _SCAN_JOB.copy()


class RTQuantAPIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet clean stdout

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, default=_clean_val).encode("utf-8")
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/api/health":
                self._send_json({"ok": True, "ledger": str(LEDGER_PATH), "phase": 6})
            elif parsed.path in ("/api/tearsheets", "/api/risk", "/api/exits"):
                if parsed.path == "/api/exits":
                    from read_exits import load
                elif parsed.path == "/api/risk":
                    from read_risk import load
                else:
                    from read_tearsheets import load
                try:
                    self._send_json(load(ROOT))
                except (OSError, KeyError, ValueError) as exc:
                    self._send_json({"error": str(exc)}, status=409)
            elif parsed.path == "/api/prospective":
                status = _paper_status()
                self._send_json(dict(prospective_ledger.snapshot(), scan_status=status, primary="A2",
                                     paper_only=True, cadence="On demand"))
            elif parsed.path == "/api/four":
                self._send_json(dict(four_ledger.snapshot(), scan_status=dict(state="idle",error=None),
                                     primary="A2", paper_only=True, cadence="Archived"))
            elif parsed.path == "/api/scan-status":
                self._send_json(_scan_status())
            elif parsed.path == "/api/forward":
                self._send_json(_forward_report())
            elif parsed.path in ("/api/variants", "/api/veto", "/api/sizing", "/api/dynamic", "/api/overlays", "/api/early"):
                report = _variants_report(parsed.path.rsplit("/", 1)[1])
                self._send_json(report, status=409 if "error" in report else 200)
            elif parsed.path == "/api/overview":
                self._send_json(_build_overview())
            elif parsed.path == "/api/paper-orders":
                with _SCAN_LOCK, PaperLedger(LEDGER_PATH) as ledger:
                    df = ledger.con.execute(
                        """
                        SELECT *
                        FROM paper_orders
                        WHERE cohort = 'phase6' AND status != 'VOID'
                        ORDER BY created_at DESC
                        """
                    ).df()
                self._send_json({"orders": _df_to_records(df)})
            elif parsed.path in ("/api/historical-trades", "/api/research"):
                report = _phase6_report()
                self._send_json(report, status=409 if "error" in report else 200)
            elif parsed.path == "/api/candles":
                event_id = (qs.get("event_id") or [""])[0]
                ticker = (qs.get("ticker") or [None])[0]
                if not event_id:
                    self._send_json({"error": "event_id query param is required"}, status=400)
                    return
                self._send_json(_build_candles_response(event_id, ticker))
            else:
                self._send_json({"error": "not_found", "path": parsed.path}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            origin = self.headers.get("Origin")
            if origin and urllib.parse.urlparse(origin).hostname not in {"localhost", "127.0.0.1", "::1"}:
                self._send_json({"error": "Local dashboard requests only."}, status=403)
                return
            if parsed.path == "/api/prospective/scan":
                self._send_json(_paper_status(start=True), status=202)
                return
            if parsed.path == "/api/four/scan":
                self._send_json({"error": "Archived cohort. Use the prospective scanner."}, status=410)
                return
            if parsed.path == "/api/scan" and parsed.query == "async=1":
                self._send_json(_scan_status(start=True), status=202)
                return
            if parsed.path == "/api/scan":
                with _SCAN_LOCK:
                    res = run_live_scan(ledger_path=LEDGER_PATH, skip_youtube=False)
                self._send_json(res)
            elif parsed.path == "/api/settle":
                with _SCAN_LOCK:
                    res = run_live_scan(ledger_path=LEDGER_PATH, settle_only=True)
                self._send_json(res)
            else:
                self._send_json({"error": "not_found"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def serve(host: str = "127.0.0.1", port: int = 8010) -> None:
    prospective_ledger.initialize()
    # Pre-warm candle index in background
    threading.Thread(target=_load_candle_index, daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), RTQuantAPIHandler)
    print(f"RT-Quant API server listening on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
