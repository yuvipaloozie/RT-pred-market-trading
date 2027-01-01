"""Export both Phase 0 and Phase 1-2 Jupyter notebooks to standalone Robinhood-minimalist HTML reports.

Outputs:
  - notebooks/01_rotten_tomatoes/rt_01_market_audit.html       (from notebooks/01_rotten_tomatoes/rt_01_market_audit.ipynb)
  - notebooks/01_rotten_tomatoes/rt_02_score_forecasts.html (from notebooks/01_rotten_tomatoes/rt_02_score_forecasts.ipynb)
"""

from __future__ import annotations

import html as html_lib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


CSS = """
  * { box-sizing:border-box; }
  body { margin:0; background:#FFFFFF; color:#0A0B0D; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Inter,Helvetica,Arial,sans-serif; font-variant-numeric:tabular-nums; -webkit-font-smoothing:antialiased; line-height:1.58; }
  .wrap { max-width:960px; margin:0 auto; padding:40px 28px 72px 28px; }
  .top-bar { display:flex; justify-content:space-between; align-items:baseline; padding-bottom:16px; border-bottom:1px solid #E5E7EB; margin-bottom:30px; }
  .brand { font-size:13px; font-weight:600; } .brand span { color:#6B7280; font-weight:400; margin-left:8px; }
  .meta-date { font-size:12px; color:#6B7280; }
  .hero { margin-bottom:32px; }
  .hero-kicker { font-size:12px; font-weight:600; color:#00C805; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px; }
  .hero h1 { font-size:30px; font-weight:600; letter-spacing:-0.03em; margin:0 0 8px 0; }
  .hero-sub { font-size:14.5px; color:#6B7280; margin:0 0 24px 0; max-width:780px; }
  .metrics { display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid #E5E7EB; border-bottom:1px solid #E5E7EB; padding:18px 0; gap:16px; }
  .m-lbl { font-size:11.5px; color:#6B7280; margin-bottom:4px; }
  .m-val { font-size:23px; font-weight:600; letter-spacing:-0.02em; }
  .m-val.pos { color:#00C805; } .m-val.neg { color:#FF5000; }
  .m-sub { font-size:11.5px; color:#6B7280; margin-top:2px; }
  .part-banner { margin:36px 0 8px 0; padding:10px 14px; background:#F9FAFB; border-left:3px solid #0A0B0D; font-size:12px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:#0A0B0D; }
  .section { padding:26px 0; border-bottom:1px solid #E5E7EB; }
  .section h2 { font-size:17.5px; font-weight:600; letter-spacing:-0.015em; margin:0 0 10px 0; }
  .sec-desc { font-size:13.8px; color:#374151; margin:0 0 14px 0; max-width:860px; }
  .sec-desc ul, .sec-desc ol { margin:6px 0 6px 20px; padding:0; }
  .sec-desc li { margin:4px 0; }
  .chart-box { margin:12px 0; }
  .chart-box img { max-width:100%; height:auto; display:block; border-radius:4px; }
  code { background:#F7F8F9; padding:1px 5px; border-radius:3px; font-size:12px; font-family:ui-monospace,Menlo,Consolas,monospace; }
  .code-toggle { margin-top:10px; font-size:12px; color:#6B7280; }
  .code-toggle summary { cursor:pointer; user-select:none; font-weight:500; }
  .code-blk, .out-blk { margin:8px 0 0 0; padding:11px 14px; border:1px solid #E5E7EB; border-radius:6px; font-family:ui-monospace,Menlo,Consolas,monospace; font-size:11.2px; overflow-x:auto; white-space:pre; line-height:1.45; }
  .code-blk { background:#F7F8F9; color:#0A0B0D; }
  .out-blk { background:#FFFFFF; color:#374151; border-left:3px solid #00C805; }
  .tbl-wrap { margin:14px 0; overflow-x:auto; border:1px solid #E5E7EB; border-radius:6px; }
  .trade-tbl { width:100%; border-collapse:collapse; font-size:11.6px; }
  .trade-tbl th { background:#F9FAFB; color:#374151; font-weight:600; text-align:right; padding:8px 9px; border-bottom:1px solid #E5E7EB; white-space:nowrap; }
  .trade-tbl th.l, .trade-tbl td.l { text-align:left; }
  .trade-tbl td { padding:7px 9px; border-bottom:1px solid #F3F4F6; text-align:right; white-space:nowrap; color:#0A0B0D; }
  .trade-tbl tr:hover td { background:#FAFAFB; }
  .trade-tbl tfoot td { background:#F9FAFB; font-weight:600; border-top:1.5px solid #D1D5DB; border-bottom:none; }
  .pill { display:inline-block; padding:1px 6px; border-radius:999px; font-size:10.5px; font-weight:600; letter-spacing:0.02em; }
  .pill-win { background:#E6F9E6; color:#008A04; }
  .pill-loss { background:#FFEBE6; color:#D93800; }
  .num-pos { color:#008A04; font-weight:600; }
  .num-neg { color:#D93800; font-weight:600; }
  @media (max-width:720px) { .metrics { grid-template-columns:repeat(2,1fr); } }
"""


def _inline_md(text: str) -> str:
    s = html_lib.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def _render_md_body(lines: list[str]) -> str:
    parts: list[str] = []
    in_ul = False
    in_ol = False
    for raw in lines:
        line = raw.strip()
        if not line or line == "---":
            if in_ul:
                parts.append("</ul>")
                in_ul = False
            if in_ol:
                parts.append("</ol>")
                in_ol = False
            continue
        if line.startswith("* ") or line.startswith("- "):
            if in_ol:
                parts.append("</ol>")
                in_ol = False
            if not in_ul:
                parts.append("<ul>")
                in_ul = True
            parts.append(f"<li>{_inline_md(line[2:])}</li>")
        elif re.match(r"^\d+\.\s+", line):
            if in_ul:
                parts.append("</ul>")
                in_ul = False
            if not in_ol:
                parts.append("<ol>")
                in_ol = True
            parts.append(f"<li>{_inline_md(re.sub(r'^\d+\.\s+', '', line))}</li>")
        else:
            if in_ul:
                parts.append("</ul>")
                in_ul = False
            if in_ol:
                parts.append("</ol>")
                in_ol = False
            parts.append(f"<p>{_inline_md(line)}</p>")
    if in_ul:
        parts.append("</ul>")
    if in_ol:
        parts.append("</ol>")
    return "\n".join(parts)


def render_notebook_to_html(
    nb_path: Path,
    out_path: Path,
    *,
    title: str,
    brand_sub: str,
    meta_date: str,
    kicker: str,
    hero_h1: str,
    hero_sub: str,
    kpis: list[tuple[str, str, str, str]],
) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]

    kpi_html = "\n".join(
        f'<div><div class="m-lbl">{lbl}</div><div class="m-val {cls}">{val}</div><div class="m-sub">{sub}</div></div>'
        for lbl, val, cls, sub in kpis
    )

    body_chunks: list[str] = []
    i = 0
    # Skip cell 0 if it's the top-level hero markdown
    if cells and cells[0]["cell_type"] == "markdown":
        i = 1

    while i < len(cells):
        c = cells[i]
        if c["cell_type"] == "markdown":
            md_lines = [l.rstrip("\n") for l in c["source"]]
            # Extract optional PART banner (`# PART ...`) and section heading (`## ...`)
            part_title = None
            sec_heading = None
            desc_lines: list[str] = []
            for ln in md_lines:
                s = ln.strip()
                if s.startswith("# PART "):
                    part_title = s[2:].strip()
                elif s.startswith("## "):
                    sec_heading = s[3:].strip()
                elif s == "---":
                    continue
                else:
                    desc_lines.append(ln)

            if part_title:
                body_chunks.append(f'<div class="part-banner">{html_lib.escape(part_title)}</div>')

            # Pair with the immediately following code cell if present
            code_cell = cells[i + 1] if (i + 1 < len(cells) and cells[i + 1]["cell_type"] == "code") else None
            sec_parts = ['<section class="section">']
            if sec_heading:
                sec_parts.append(f"<h2>{_inline_md(sec_heading)}</h2>")
            desc_html = _render_md_body(desc_lines)
            if desc_html:
                sec_parts.append(f'<div class="sec-desc">{desc_html}</div>')

            if code_cell is not None:
                sec_parts.append(_render_code_outputs(code_cell))
                i += 2
            else:
                i += 1
            sec_parts.append("</section>")
            body_chunks.append("\n".join(sec_parts))
        else:
            # Standalone code cell (e.g., setup cell)
            sec_parts = ['<section class="section">']
            sec_parts.append("<h2>00 &middot; Environment &amp; PIT Data Store Audit</h2>")
            sec_parts.append(_render_code_outputs(c))
            sec_parts.append("</section>")
            body_chunks.append("\n".join(sec_parts))
            i += 1

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{html_lib.escape(title)}</title>
<style>{CSS}</style></head><body><div class="wrap">
  <div class="top-bar">
    <div class="brand">RT Markets <span>{html_lib.escape(brand_sub)}</span></div>
    <div class="meta-date">{meta_date}</div>
  </div>
  <header class="hero">
    <div class="hero-kicker">{kicker}</div>
    <h1>{html_lib.escape(hero_h1)}</h1>
    <p class="hero-sub">{hero_sub}</p>
    <div class="metrics">
      {kpi_html}
    </div>
  </header>
  {"".join(body_chunks)}
</div></body></html>
"""
    out_path.write_text(doc, encoding="utf-8")
    print(f"Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def _render_code_outputs(cell: dict) -> str:
    parts: list[str] = []
    for out in cell.get("outputs", []):
        otype = out.get("output_type")
        if otype == "display_data" and "image/png" in out.get("data", {}):
            b64 = out["data"]["image/png"].replace("\n", "")
            parts.append(f'<div class="chart-box"><img src="data:image/png;base64,{b64}" alt="chart"/></div>')
        elif otype == "display_data" and "text/html" in out.get("data", {}):
            raw_html = "".join(out["data"]["text/html"])
            parts.append(raw_html)
        elif otype == "stream":
            txt = "".join(out.get("text", [])).strip()
            if txt:
                parts.append(f'<pre class="out-blk">{html_lib.escape(txt)}</pre>')
    code_src = "".join(cell.get("source", [])).strip()
    if code_src:
        parts.append(
            f'<details class="code-toggle"><summary>Show Python code</summary>'
            f'<pre class="code-blk">{html_lib.escape(code_src)}</pre></details>'
        )
    return "\n".join(parts)


def main() -> None:
    # 1. Phase 0 Notebook -> notebooks/01_rotten_tomatoes/rt_01_market_audit.html
    render_notebook_to_html(
        ROOT / "notebooks" / "01_rotten_tomatoes" / "rt_01_market_audit.ipynb",
        ROOT / "notebooks/01_rotten_tomatoes/rt_01_market_audit.html",
        title="RT Markets · Phase 0 Institutional Audit",
        brand_sub="Phase 0 Institutional Market Audit",
        meta_date="Apr 2024 &ndash; Dec 2026 &middot; Kalshi + Polymarket",
        kicker="Edge Verified &middot; Pre-Embargo Optimism Tax + Order-Flow + Cross-Venue",
        hero_h1="Phase 0: Rotten Tomatoes Prediction Markets Audit",
        hero_sub=(
            "Exhaustive market-side audit of Kalshi's finalized RT universe (92 movies, 1,111 strikes, "
            "70.76M contracts) across T-14d to T-1d horizons, strike ladders, 2024&ndash;2026 regimes, "
            "tick-level order-flow imbalance, and 169 resolved Polymarket RT events."
        ),
        kpis=[
            ("T-7d Optimism Bias", "-6.06%", "neg", "Y - P &middot; Clustered p = 0.001"),
            ("Pre-Embargo Taker Skew", "57.9% YES", "neg", "Optimism Tax &middot; 200 strikes"),
            ("Cross-Venue Universe", "261 films", "", "92 Kalshi + 169 Polymarket"),
            ("Median Bid-Ask Spread", "3.0&cent;", "pos", "0/176 monotonicity violations"),
        ],
    )

    # 2. Phase 1 & 2 Notebook -> notebooks/01_rotten_tomatoes/rt_02_score_forecasts.html
    render_notebook_to_html(
        ROOT / "notebooks" / "01_rotten_tomatoes" / "rt_02_score_forecasts.ipynb",
        ROOT / "notebooks/01_rotten_tomatoes/rt_02_score_forecasts.html",
        title="RT Markets · Notebook 2: Distributional ML & PIT Corpus (Phase 1 & 2)",
        brand_sub="Notebook 2 &middot; PIT Data Warehouse &amp; 10-Model Distributional ML",
        meta_date="2,323 Films &middot; 20,444 Wikimedia Rows &middot; 32 PIT Features",
        kicker="Zero Lookahead Verified &middot; Pure Distributional PDF/CDF Development",
        hero_h1="Phase 1 &amp; 2: PIT Film Corpus &amp; Distributional ML Benchmark",
        hero_sub=(
            "Strictly point-in-time DuckDB + Parquet warehouse (2,323 theatrical films, 20,444 pre-release Wikimedia "
            "pageviews, 99%+ cast/producer coverage), 10-model PDF/CDF benchmark (CatBoost, LightGBM, XGBoost, ExtraTrees, "
            "Quantile-GBDT, Ridge, MLP, Super-Ensemble), Confusion Matrices, ROC/Learning Curves, Unimodal PDFs, and Regime B Updating."
        ),
        kpis=[
            ("Best Base-Rate (Ridge/Cat)", "r = +0.42", "pos", "Up from 0.102 &middot; Ens CRPS 12.44"),
            ("PIT Film Corpus", "2,323 films", "", "20,444 Wikimedia rows &middot; 0 leaks"),
            ("Unimodal Bell PDFs", "0 / 83 spikes", "pos", "alpha, beta >= 1.25 &middot; Bias +0.19"),
            ("Regime B Overlay", "+18.2% CRPS", "pos", "k=15 vs Naive &middot; p = 0.022"),
        ],
    )

    # 3. Phase 3 Notebook -> notebooks/01_rotten_tomatoes/rt_04_trading_tests.html
    nb3_path = ROOT / "notebooks" / "01_rotten_tomatoes" / "rt_04_trading_tests.ipynb"
    if nb3_path.exists():
        render_notebook_to_html(
            nb3_path,
            ROOT / "notebooks/01_rotten_tomatoes/rt_04_trading_tests.html",
            title="RT Markets · Notebook 3: Trading Validation & Industrial Stress-Test Suite",
            brand_sub="Notebook 3 &middot; Walk-Forward Backtest &amp; Monte Carlo Stress Suite",
            meta_date="Walk-Forward OOS &middot; 2,000-Path Monte Carlo &middot; Slippage Breakeven",
            kicker="Industrial Quant Validation &middot; 5-Sleeve Comparison &amp; 2-Stage Hierarchical MC",
            hero_h1="Phase 3: Trading Validation, Sensitivity &amp; Monte Carlo Stress Suite",
            hero_sub=(
                "Dedicated trading proof on frozen OOS Regime A predictions (35&ndash;92&cent; clean sleeve, longshot bucket excised): "
                "T-14d..T-5d horizon sweep, 5-sleeve comparison (Blind Short-YES, M2 Cal-Only, M3 Full, Unfiltered 8&ndash;92&cent;, "
                "Haircut Passive Maker) vs. 5% T-Bill hurdle, Compounded Sharpe &amp; Calmar 2D plateaus, Holm-adjusted bootstrap, "
                "and 2-Stage Hierarchical Monte Carlo."
            ),
            kpis=[
                ("Primary S3 (35&ndash;92&cent;, T-14d)", "+49.4%", "pos", "Net Taker &middot; CompSR 2.13 &middot; MaxDD 8.5%"),
                ("Haircut Maker (50%+1.5&cent;)", "+24.6%", "pos", "CompSR 1.95 &middot; T-7d +41.2% (cSR 3.11)"),
                ("Bootstrap (n=40 Films)", "p = 0.037", "pos", "Holm4 p = 0.148 &middot; Pilot Target n &ge; 100"),
                ("2-Stage MC (0.15x Pilot)", "97.0% Profit", "pos", "P(DD&ge;20%) 7.1% &middot; 0.25x -4% Decay 91.2%"),
            ],
        )


if __name__ == "__main__":
    main()
