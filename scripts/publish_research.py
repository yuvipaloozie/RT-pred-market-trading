"""Render executed research, retain original analyses and put the new checks first."""
import base64
import contextlib
import html
import io
import json
import re
import sys
from pathlib import Path

import markdown
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nb

from export_notebooks_html import CSS
from reader_guide import annotate

INTRO = {
    "phase0_rt_market_audit": ("When does the market overprice YES?",
        "The midpoint sits halfway between the best bid and ask. Compare it with how often YES won. Paying the ask can erase an apparent gain."),
    "phase0_5_cross_vertical_screener": ("Does the gap appear outside film markets?",
        "The screen compares several markets at once. A few large wins can change the ranking."),
    "phase0_5b_companion_verticals_eda": ("Can NO buyers cover trading costs?",
        "The test adds fees and 1¢ per contract. One week can change the result in small samples."),
    "phase1_2_distributional_model": ("How well does the market forecast the final score?",
        "These models predict a range of critic scores. We could not verify when some inputs became public."),
    "phase2b_baserate_v2_research": ("Do additional film features improve forecasts?",
        "Compare errors on the same films. A better score forecast can still lead to worse trades. Phase 6 excludes inputs without reliable timestamps."),
    "phase3_trading_validation_stress_tests": ("What survives the timing checks?",
        "The first chart compares forecasts. The earlier simulations settle trades in closing order. Phase 6 tracks cash as trades open and close."),
}


CHART_THEME = """
import matplotlib.pyplot as plt
plt.rcParams.update({
    'figure.facecolor':'white', 'axes.facecolor':'white', 'axes.edgecolor':'#E5E7EB',
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.labelcolor':'#525965',
    'axes.titlecolor':'#0A0B0D', 'axes.titlesize':12, 'axes.labelsize':11, 'font.size':10.5, 'axes.titleweight':'semibold',
    'xtick.color':'#525965', 'ytick.color':'#525965', 'legend.frameon':False,
    'grid.color':'#E6EAEE', 'grid.linewidth':.9, 'axes.axisbelow':True,
    'font.sans-serif':['Segoe UI', 'DejaVu Sans', 'Arial'], 'figure.dpi':140,
    'axes.prop_cycle':plt.cycler(color=['#00C805','#2563EB','#6B7280','#FF5000']),
})
"""


def add_analysis(book, heading, note, code, namespace):
    if not any(c.cell_type == "code" for c in book.cells):
        code = CHART_THEME + code
    book.cells.append(nb.v4.new_markdown_cell(f"## {heading}\n\n{note}"))
    cell = nb.v4.new_code_cell(code.strip())
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        exec(cell.source, namespace)
    if log.getvalue():
        cell.outputs.append(nb.v4.new_output("stream", name="stdout", text=log.getvalue()))
    for number in plt.get_fignums():
        png = io.BytesIO()
        plt.figure(number).savefig(png, format="png", dpi=150, bbox_inches="tight")
        cell.outputs.append(nb.v4.new_output("display_data", data={
            "image/png":base64.b64encode(png.getvalue()).decode()}))
    plt.close("all")
    book.cells.append(cell)


PHASES = dict(zip([*INTRO, "phase6_independent_validation"], ["0", "0.5", "0.5b", "1–2", "2b", "3", "6"]))
SECTIONS = {
    "0": ["Films and final scores", "Spreads by price", "Quoted probabilities and outcomes",
          "Scores implied by the strike ladder", "Pricing errors by volume", "What predicts a pricing error?",
          "Price changes after large moves", "Returns after trading costs", "Cumulative profit per dollar at risk",
          "Festival and wide releases"],
    "0.5": ["Pricing gaps by category", "Returns after fees", "Liquidity and trading costs",
            "Monthly returns across categories", "Earnings calls", "Media appearances and speeches", "Awards"],
    "0.5b": ["Prices and volume", "Bid and ask spreads", "Returns by entry date", "Entry date and contract price",
             "Calibration by category", "Five predictors of pricing error", "Price drift after a spike",
             "Sensitivity to costs and large wins", "Cumulative returns by event"],
    "1–2": ["Training sample by year", "Base rates by film type", "Ten score forecasts",
            "Classification errors and learning curves", "Individual film forecasts", "Forecast skill by entry date",
            "Which inputs improve calibration?", "Film features versus market prices",
            "Forecasts for festival releases", "Simulated early reviews"],
    "2b": ["When did each input become available?", "Forecast errors across three feature sets",
           "Twelve models on the same films", "Learning curves and training size", "Score errors and trading results"],
    "3": ["Entry dates", "Five trading rules", "Sensitivity to execution costs", "Returns by year and contract type",
          "Festival exclusions and matched comparisons", "Edge thresholds and Kelly sizing", "Risk across multiple strikes",
          "Returns without the largest wins", "Random sides and resampled films", "Simulated drawdowns", "Trade ledger"],
}


def diagnostic_metrics(book, phase):
    """Show the figures from the executed diagnostic, using its reported precision."""
    rows = re.findall(r"^(.+?)   (\d+) events / (\d+) weeks   ([+-][\d.]+) \[",
                      book.cells[2].outputs[0].text, flags=re.M)
    if not rows:
        raise ValueError(f"No diagnostic results for phase {phase}")
    units = {"0":" pp", "0.5":" pp", "0.5b":"¢"}.get(phase, "")
    metrics = []
    if len(rows) == 2:
        metrics.extend([("Films", rows[0][1], "Matched forecasts"), ("Weeks", rows[0][2], "Closing dates")])
    elif len(rows) == 3:
        metrics.append(("Events", str(sum(int(r[1]) for r in rows)), "All three categories"))
    elif len(rows) > 4:
        metrics.append(("Categories", str(len(rows)), "Three examples shown"))
        rows = [r for r in rows if r[0] in ("Earnings Mentions","Media/Speech Mentions","Macro Control")]
    for label, n, weeks, value in rows:
        metrics.append((label, f"{float(value):+.3f}{units}", f"{n} events · {weeks} weeks"))
    return metrics


KICKER = {
    "0":"YES settlement rate less quoted midpoint",
    "0.5":"YES settlement rate less quoted midpoint",
    "0.5b":"NO profit per contract after fees and 1¢ of slippage",
    "1–2":"Market CRPS less model CRPS",
    "2b":"Reduction in forecast error with version 2",
    "3":"M2 Brier loss less M3 Brier loss, multiplied by 1,000",
    "6":"YES prices and outcomes · Historical evidence",
}


def hero_strip(metrics):
    cells = []
    for label, value, note in metrics:
        shade = "pos" if value.startswith("+") else "neg" if value.startswith(("-", "−")) else ""
        cells.append(f'<div><div class="m-lbl">{html.escape(label)}</div>'
                     f'<div class="m-val {shade}">{html.escape(value)}</div>'
                     f'<div class="m-sub">{html.escape(note)}</div></div>')
    return '<div class="metrics">' + "".join(cells) + '</div>'


def chart_view(graphic, heading):
    """Let readers enlarge charts on small screens without moving the page."""
    label = html.escape(heading, quote=True)
    return (f'<div class="chart"><label><input type="checkbox"> Enlarge chart</label>'
            f'<div tabindex="0" role="region" aria-label="{label}">{graphic}</div></div>')


def publish(book, stem, rid):
    filename = Path("notebooks") / (stem+".ipynb")
    title = book.cells[0].source.splitlines()[0].strip("# ")
    phase = PHASES[stem]
    metrics = diagnostic_metrics(book, phase) if stem in INTRO else book.metadata["hero_metrics"]
    annotate(book, phase)
    strip = hero_strip(metrics)
    chapters = dict(book.metadata.get("chapters", []))
    if chapters:
        strip += '<nav class="chapters" aria-label="Topics">' + "".join(
            f'<a href="#s{i}">{label}</a>' for i, label in chapters.items()) + '</nav>'
    nav = " ".join(f'<a href="{key}.html" title="{html.escape(INTRO[key][0]) if key in INTRO else "Independent validation"}">{label}</a>'
                   if key != stem else f'<strong aria-current="page">{label}</strong>' for key,label in PHASES.items())
    page = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{CSS}pre{{overflow:auto;font:13px/1.6 Consolas,monospace;padding:14px;background:#f6f8f9}}
details{{margin:16px 0;color:#52606b}}summary{{cursor:pointer}}img,svg{{max-width:100%;height:auto}}
h2{{margin-top:38px}}a{{color:#2254BF}}
.hero-kicker,.m-val.pos{{color:#008004}}.m-val.neg{{color:#D93800}}
.m-lbl,.m-sub,.code-toggle{{color:#565E6C}}.metrics>div{{min-width:0;overflow-wrap:anywhere}}
.section h3{{margin:28px 0 8px;padding:10px 14px;border-left:3px solid #0A0B0D;background:#F9FAFB;font-size:14px}}
.top-bar,nav{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:13px}}
nav a,nav strong{{padding:5px 3px;text-underline-offset:4px}}nav strong{{border-bottom:2px solid #008a04}}
.hero p,.section p{{font-size:14px;color:#374151;max-width:78ch;margin:8px 0 16px}}
.section details + p{{border-left:2px solid #2563EB;padding-left:14px;margin-top:16px}}
.section table{{display:block;max-width:100%;overflow-x:auto}}
.section .trade-tbl{{display:table}}
summary{{padding:6px 0}}img,svg{{display:block;margin:16px auto}}
footer{{padding-top:26px;font-size:12px;color:#52606b;overflow-wrap:anywhere}}
table{{width:100%;border-collapse:collapse;font-size:12px}}td,th{{padding:7px 9px;border-bottom:1px solid #e5e7eb}}
@media(max-width:640px){{.wrap{{padding:18px 14px}}.hero h1{{font-size:25px}}nav{{gap:9px}}}}
@media print{{details,nav{{display:none}}pre{{white-space:pre-wrap}}h2{{break-after:avoid}}}}
body{{font-family:"Google Sans","Segoe UI",sans-serif}}
.wrap{{max-width:1030px;padding-top:22px}}
.top-bar{{background:#0a0b0d;color:white;border-radius:10px;padding:10px 16px;align-items:center}}
.brand span,.top-bar a{{color:#f0f4f7}}nav strong{{background:#96ed6b;color:#102408;border:0;border-radius:5px;padding:5px 10px}}
.hero p,.section p{{font-size:16px;line-height:1.58;max-width:76ch}}
.section h2{{font-size:21px;line-height:1.32}}
.section .chapter{{color:#087037;font-size:14px;font-weight:600}}
.chapters{{margin-top:16px;gap:6px 20px}}
.chapters a{{font-size:15px;font-weight:500}}
.section details{{margin:3px 0;font-size:14px}}
.section summary{{width:fit-content;color:#384e6a}}
.section img,.section svg{{max-width:100%;height:auto}}
.section,.hero{{overflow-wrap:anywhere}}
.section{{scroll-margin-top:12px}}
.metrics{{font-variant-numeric:tabular-nums;gap:14px}}
@media(max-width:710px){{.metrics{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}}.m-val{{font-size:21px}}.section h2{{font-size:19px}}.section p,.hero p{{font-size:15px}}}}
.chart>div{{overflow-x:auto}}
.chart label{{display:none}}
@media screen and (max-width:800px){{
.chart label{{display:inline-flex;align-items:center;gap:6px;color:#2254BF;font-size:14px;cursor:pointer;padding:7px 0}}
.chart:has(input:checked) :is(img,svg){{min-width:900px}}
}}
</style><body><main class="wrap">
<div class="top-bar"><span class="brand">RT Markets <span>Notebook {phase}</span></span><nav aria-label="Research phases"><a href="research_guide.html">Start here</a> Phase {nav}</nav></div>
<header class="hero"><div class="hero-kicker">{KICKER[phase]}</div>"""]
    count = 0
    closing = "</header>"
    heading = title
    number = 0
    for c in book.cells:
        if c.cell_type == "markdown":
            if c.source.startswith("## "):
                number += 1
                heading = c.source.splitlines()[0][3:]
                c.source = f"## {number:02} · " + c.source[3:]
                page.append(f'{closing}<section class="section" id="s{number}">')
                closing = "</section>"
                if number in chapters:
                    page.append(f'<p class="chapter">{chapters[number]}</p>')
            page.append(markdown.markdown(c.source, extensions=["tables","fenced_code"]))
            if c.source.startswith("## ") and number in chapters:
                c.source += f'\n\n<a id="s{number}"></a>'
            if c is book.cells[0]:
                page.append(strip)
                # Notebook viewers do not load the standalone HTML stylesheet.
                summary = "".join(
                    f'<td style="text-align:left;padding:10px"><small>{html.escape(label)}</small><br>'
                    f'<strong style="font-size:1.4em">{html.escape(value)}</strong><br>'
                    f'<small>{html.escape(note)}</small></td>' for label, value, note in metrics)
                if chapters:
                    c.source += "\n\n" + " · ".join(f"[{label}](#s{i})" for i, label in chapters.items())
                c.source += f'\n\n**{KICKER[phase]}**\n\n<table><tr>{summary}</tr></table>'
                c.source += '\n\n[Start here](../research_guide.html) for a guide to the studies.'
            continue
        count += 1
        c.execution_count = count
        code = f'<details class="code-toggle"><summary>Python source · {count}</summary><pre class="code-blk">{html.escape(c.source)}</pre></details>'
        has_chart = any({"image/png","image/svg+xml"}.intersection(o.get("data", {})) for o in c.outputs)
        for o in c.outputs:
            if o.output_type=="error":
                raise ValueError(o.ename)
            data = o.get("data",{})
            if "image/png" in data:
                page.append(chart_view(f"""<img alt="{html.escape(heading)}" src="data:image/png;base64,{data['image/png']}">""", heading))
            elif "image/svg+xml" in data:
                page.append(chart_view(data["image/svg+xml"], heading))
            elif "text/html" in data:
                page.append('<div style="max-width:100%;overflow:auto">'+data["text/html"]+'</div>')
            else:
                text = o.get("text",data.get("text/plain",""))
                if text.strip():
                    output = '<pre class="out-blk">'+html.escape("\n".join(line.rstrip() for line in text.splitlines()))+"</pre>"
                    if has_chart or len(text.splitlines()) > 15 or text.startswith("Run "):
                        output = f'<details><summary>Values and calculations</summary>{output}</details>'
                    page.append(output)
        page.append(code)
    page.append(f'{closing}<footer>Run {html.escape(rid)} · <a href="{filename.as_posix()}">Download notebook</a></footer>')
    book.metadata["phase6_run"] = rid
    # Keep links to notebook cells stable between publications.
    for i, cell in enumerate(book.cells):
        cell.id = f"report-{i:03}"
    nb.validate(book)
    nb.write(book, filename)
    if stem == "phase0_rt_market_audit":
        book.cells[0].source = book.cells[0].source.replace("../research_guide.html", "research_guide.html")
        nb.write(book, Path(filename.name))
    Path(stem+".html").write_text("\n".join(page)+"</main></body></html>", encoding="utf8")
    print(stem, count, "code cells")


SETUP = """
from pathlib import Path
import sys, os
if Path.cwd().name == 'notebooks':
    os.chdir('..')
sys.path.insert(0, str(Path('scripts').resolve()))
sys.path.insert(0, str(Path('src').resolve()))
"""


WEEK_INTRO = ("Does the closing week affect the result?",
              "We resample whole weeks because events in one week can move together. "
              "The sign test assumes symmetric weekly effects. We adjust p-values only for comparisons in this chart.")
ARCHIVE_INTRO = "### Earlier study\n\nThese results use the original rules. Phase 6 tracks available cash and settlement times."


def refresh_archive(stem, rid):
    """Rebuild reading notes while retaining executed code and outputs."""
    book = nb.read(Path("notebooks") / (stem + ".ipynb"), as_version=4)
    if book.metadata["phase6_run"] != rid:
        raise ValueError(f"{stem} belongs to another run")
    title, note = INTRO[stem]
    code = [c for c in book.cells if c.cell_type == "code"]
    labels = SECTIONS[PHASES[stem]]
    setup = 1 if stem == "phase0_rt_market_audit" else 2
    if len(code) != len(labels) + setup:
        raise ValueError(f"Unexpected sections in {stem}")
    book.cells = [nb.v4.new_markdown_cell(f"# {title}\n\n{note}"),
                  nb.v4.new_markdown_cell("## " + "\n\n".join(WEEK_INTRO)), code[0],
                  nb.v4.new_markdown_cell(ARCHIVE_INTRO), *code[1:setup]]
    for label, cell in zip(labels, code[setup:], strict=True):
        book.cells.extend([nb.v4.new_markdown_cell("## " + label), cell])
    publish(book, stem, rid)


def historical(source, stem, rid):
    title, note = INTRO[stem]
    original = nb.read(source/"notebooks"/(stem+".ipynb"), as_version=4)
    book = nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(f"# {title}\n\n{note}")])
    add_analysis(book, *WEEK_INTRO,
        SETUP+f"from phase6_diagnostics import diagnostic\ndiagnostic('{stem}')\n"
        "for mark in plt.gca().collections:\n"
        "    mark.set_color('#2563EB' if hasattr(mark, 'get_segments') else '#0A0B0D')", {})
    book.cells.append(nb.v4.new_markdown_cell(ARCHIVE_INTRO))
    labels = iter(SECTIONS[PHASES[stem]])
    section = 0
    for c in original.cells[1:]:
        if c.cell_type=="markdown":
            # Preserve section labels and let the rerun output speak for itself.
            headings = [l for l in c.source.splitlines() if l.startswith("#")]
            if not headings:
                continue
            label = next(labels, None)
            if not label:
                continue
            c.source = "## " + label
        else:
            c.source = c.source.replace("sys.path.insert(0, str(ROOT / \".pylibs\"))","sys.path.append(str(ROOT / \".pylibs\"))").replace("sys.path.insert(0, PYLIBS)", "sys.path.append(PYLIBS)")
            if section == 0 and stem.startswith("phase0_5b"):
                c.source = "from IPython.display import display\n"+c.source
                section += 1
            if stem.startswith("phase3"):
                c.source = c.source.replace("display_html(_tbl_html)", "from IPython.display import display, HTML\ndisplay(HTML(_tbl_html))")
            if stem == "phase0_rt_market_audit":
                setup = ("from build_rich_phase0_notebook import main as phase0\n"
                         "from IPython.display import SVG, display\n"
                         "sections = phase0(sections_only=True)\n") if section == 0 else ""
                c.source = setup+f"panel = sections[{section}]\nprint(panel['stdout'])\ndisplay(SVG(panel['svg']))"
                section += 1
        book.cells.append(c)
    publish(book, stem, rid)


def current(rid):
    book = nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(
        "# Can we profit from overpriced YES contracts?\n\nA 60¢ YES contract needs to win more than 60% of the time to cover fees. If buyers overestimate the odds, buying NO may pay. Historical quotes cannot confirm fills or when critics published reviews.")])
    from early_panels import add_early
    add_early(book, add_analysis)
    from overlay_panels import add_overlays
    add_overlays(book, add_analysis)
    from dynamic_panels import add_dynamic
    add_dynamic(book, add_analysis)
    from tearsheet_panels import add_tearsheets
    first = 1 + sum(c.source.startswith("## ") for c in book.cells)
    add_tearsheets(book, add_analysis)
    from risk_panels import add_risk
    add_risk(book, add_analysis)
    from exit_panels import add_exits
    first_exit = 1 + sum(c.source.startswith("## ") for c in book.cells)
    add_exits(book, add_analysis)
    first_stop = 1 + sum(c.source.startswith("## ") for c in book.cells)
    from stop_panels import add_stop_panels
    add_stop_panels(book, add_analysis)
    events = json.loads(Path("data/tearsheets.json").read_text())["events"]
    book.metadata["hero_metrics"] = [
        ["Eligible films", str(events["A2"]["opportunities"]), "Before trade filters"],
        *[[key, "$" + format(10000 + events[key]["net_pnl"], ",.2f"), label] for key, label in
          (("A2", "Price only"), ("S3-NO", "Model · NO"), ("S3-2", "Model · both sides"))],
    ]
    book.metadata["chapters"] = [
        [1, "Forecasts"], [9, "Strategy key"], [first, "Performance"],
        [first+4, "Risk"], [first_exit, "Exits"], [first_stop, "Stops"], [first_stop+2, "ML vs sizing"],
        [1+sum(c.source.startswith("## ") for c in book.cells), "Earlier tests"],
    ]
    from four_panels import add_four
    add_four(book, add_analysis)
    from sizing_panels import add_sizing
    add_sizing(book, add_analysis)
    from veto_panels import add_veto
    add_veto(book, add_analysis)
    from variant_panels import add_variants
    add_variants(book, add_analysis)
    env = {}
    add_analysis(book, "Earlier $2,500 study · 100 contracts per order",
        "Each rule selects one strike per film. NO buys the NO contract closest to 50 cents. M2 calibrates the midpoint using earlier settlements. M3 also uses the film title and prices across strikes. We excluded film data without reliable publication dates.",
        SETUP+"""
import json, pandas as pd, numpy as np, matplotlib.pyplot as plt
r=json.loads(Path('data/phase6.json').read_text())
books=json.loads((Path('data/phase6')/r['run_id']/'ledgers.json').read_text())
print('Run',r['run_id'],r['assumption'])
print('Mean quote age %.1f hours, maximum %.1f hours' % (r['quote_age']['mean'],r['quote_age']['max']))
results=pd.DataFrame(r['results']).query('capital==2500')
print(results[['horizon','strategy','opportunities','n_trades','wins','ending_equity','return_pct','max_dd_pct']].round(2).to_string(index=False))
colors=['#00C805','#2563EB','#FF5000']
fig,ax=plt.subplots(figsize=(9,4))
for strategy,color in zip(['NO','M2','M3'],colors):
    df=pd.DataFrame(books['2500-7-'+strategy])
    assert np.isclose(2500+df.pnl.sum(),df.equity.iloc[-1])
    ax.step(pd.to_datetime(df.label_ts,unit='s'),df.equity,where='post',label=strategy,color=color)
ax.axhline(2500,color='gray',lw=.7)
ax.set(title='Account value after each settlement, seven days to close',ylabel='Dollars')
ax.legend()
""",env)
    add_analysis(book,"Does the model add value on the same films?",
        "The left panel fixes the film list and $75 risk limit. The right counts each eligible film once and assigns zero to skipped trades. The 95% intervals use 10,000 resamples of closing weeks and omit uncertainty from prior strategy selection.",
        """
matched=pd.DataFrame(r['matched'])
print('Shared films:',matched.opportunities.unique())
pairs=pd.DataFrame(r['comparisons']).query('equal').copy()
print(pairs.round(3).to_string(index=False))
fig,(a,b)=plt.subplots(1,2,figsize=(10,4))
matched.pivot(index='horizon',columns='strategy',values='return_pct')[['NO','M2','M3']].plot.bar(ax=a,color=colors,rot=0)
a.set(xlabel='Days to close',ylabel='Return (%)',title='Common film sample')
for i,row in enumerate(pairs.itertuples()):
    b.hlines(i,*row.ci,color='#2563EB',lw=2)
    b.scatter(row.mean,i,color='#0A0B0D')
b.set_yticks(range(len(pairs)),[f'T-{x.horizon} vs {x.control}' for x in pairs.itertuples()])
b.axvline(0,color='gray',lw=.7)
b.set(xlabel='Dollars per eligible film',title='M3 advantage at fixed risk')
fig.tight_layout()
""",env)
    add_analysis(book,"Does the same YES contract get cheaper?",
        "A different mix of films can look like a change in mispricing. Here each pair requires the same ticker at both dates. We average price changes within each film and resample closing weeks. This retrospective test cannot establish the price at which an order would fill.",
        """
import duckdb, itertools
from phase6_diagnostics import _test
bars={h:duckdb.read_parquet(f'data/pit_store/phase6_{h}_all.parquet').df() for h in [14,10,7,5]}
fig,ax=plt.subplots(figsize=(8,3.2))
labels=[]
for i,(early,late) in enumerate(itertools.combinations(bars,2)):
    frame=bars[early].merge(bars[late][['ticker','mid_price']],on='ticker',validate='one_to_one')
    frame['effect']=100*(frame.mid_price_x-frame.mid_price_y)
    frame['date']=pd.to_datetime(frame.close_ts,unit='s')
    n,w,mean,lo,hi,p=_test(frame)
    label=f'T-{early} vs T-{late}'
    labels.append(label)
    print(f'{label}   {n} films   {w} weeks   {mean:+.2f} cents   [{lo:.2f}, {hi:.2f}]   adjusted p={min(1,6*p):.4f}')
    ax.hlines(i,lo,hi,lw=2,color=colors[0])
    ax.scatter(mean,i,color=colors[1])
ax.set_yticks(range(6),labels)
ax.axvline(0,color='gray',lw=.8)
ax.set_xlabel('Earlier YES midpoint less later midpoint (cents), 95% interval')
""",env)
    add_analysis(book,"Which decisions explain the difference?",
        "The first table separates strike selection from skipped films and sizing. The chart removes each eligible film from trading in turn and recalculates subsequent budgets. Forecasts stay frozen. Each dot is one omitted film.",
        """
import duckdb
from rt_quant.backtest.phase6 import replay
pool=duckdb.read_parquet('data/pit_store/phase6_7_pure.parquet').df()
rows=list(pool.itertuples())
by_event={s:{t['event_id']:t for t in books['2500-7-'+s]} for s in ('NO','M2','M3')}
fig,axes=plt.subplots(1,2,figsize=(9,3.6))
for ax,ctl in zip(axes,['M2','NO']):
    diff=[]
    for ev in sorted(set(by_event['M3'])|set(by_event[ctl])):
        a,b=by_event['M3'].get(ev),by_event[ctl].get(ev)
        case=('M3 only' if not b else 'Control only' if not a else 'Same contract and side'
              if (a['ticker'],a['side'])==(b['ticker'],b['side']) else 'Different selection')
        diff.append((case,(a or b)['title'],(a or {}).get('pnl',0)-(b or {}).get('pnl',0)))
    gap=pd.DataFrame(diff,columns=['choice','film','dollars'])
    print('M3 less',ctl)
    print(gap.groupby('choice').dollars.agg(['size','sum']).round(2))
    print(gap.loc[gap.choice!='Same contract and side'].to_string(index=False))
    loo={}
    for event in pool.event_id.unique():
        subset=[x for x in rows if x.event_id!=event]
        loo[event]=replay(subset,'M3')[0]['ending_equity']-replay(subset,ctl)[0]['ending_equity']
    vals=sorted(loo.values())
    ax.scatter(range(len(vals)),vals,color='#2563EB',s=14)
    ax.axhline(0,color='gray',lw=.8)
    ax.set(title='M3 less '+ctl,xlabel='Omission ranked by dollar difference',ylabel='Net dollars')
    print('Range after omitting one film: %.2f to %.2f' % (min(vals),max(vals)))
fig.tight_layout()
""",env)
    add_analysis(book,"How much liquidity is enough?",
        "Entries reserve cash until the last settlement for that film. Fees round up to the cent on the whole order. NO risks up to 3% of equity. M2 and M3 use 15% of Kelly, capped at 3%. Slippage worsens the selected price after the decision. A missing book triggers no trade in the live scanner.",
        """
stress=pd.DataFrame(r['stress']).query('horizon==7')
fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharey=True)
for ax,s in zip(axes,['NO','M2','M3']):
    grid=stress[stress.strategy==s].pivot(index='slip',columns='depth',values='return_pct')
    ax.imshow(grid,cmap='Blues',vmin=0,vmax=50,aspect='auto')
    for (i,j),v in np.ndenumerate(grid.values):
        ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>26 else '#132739')
    ax.set(xticks=range(len(grid.columns)),xticklabels=grid.columns,yticks=range(len(grid)),yticklabels=grid.index,title=s,xlabel='Contracts available')
axes[0].set_ylabel('Adverse cents per contract')
fig.suptitle('Seven-day return (%) at each assumed fill limit')
fig.tight_layout()
print(results.query('horizon==7')[['strategy','requested','contracts','peak_locked','max_open','capital_days']].round(2).to_string(index=False))
""",env)
    add_analysis(book,"Would these orders have been small?",
        "Compare each simulated order with total volume during the last completed daily bar. A trade can be small relative to a whole day and still exhaust the best price. The dashed line marks the size of the order.",
        """
import duckdb
q=duckdb.read_parquet('data/pit_store/phase6_7_pure.parquet').df()
trade=pd.DataFrame(r['trades']).merge(q[['ticker','volume','snapshot_ts']],on='ticker',validate='one_to_one')
print('Orders larger than the prior bar:',(trade.qty>trade.volume).sum(),'of',len(trade))
print('Median prior volume:',trade.volume.median(),'contracts')
print('Median age in hours:',((trade.entry_ts-trade.snapshot_ts)/3600).median())
fig,ax=plt.subplots(figsize=(9,3.4))
trade=trade.sort_values('volume')
ax.scatter(range(len(trade)),trade.volume,color='#2563EB',label='Prior daily volume')
ax.plot(range(len(trade)),trade.qty,'--',color='#FF5000',label='Simulated size')
ax.set(yscale='symlog',xlabel='Trades ordered by prior volume',ylabel='Contracts (log scale)')
ax.legend()
""",env)
    add_analysis(book,"What changed from the earlier backtest?",
        "The previous dashboard used 40 trades and the local notebook used 39. Both started with $10,000. The first two rows below change only the assumed depth in the new all-film replay. Comparing those rows isolates the size limit. The gap to the older studies combines several other changes.",
        """
bridge=pd.DataFrame(r['uncapped_depth']+r['all_listed']).query('horizon==14 and capital==10000')
print(bridge[['depth','films','wins','ending_equity','return_pct','max_dd_pct']].round(2).to_string(index=False))
ladder=pd.DataFrame(r['two_strike']).query('capital==2500')
one=results.query("strategy=='M3'")
print('Two strikes share one film budget')
print(ladder[['horizon','films','n_trades','ending_equity','max_dd_pct']].round(2).to_string(index=False))
fig,ax=plt.subplots(figsize=(8,3))
for i,(d,label) in enumerate([(one,'One strike'),(ladder,'Up to two strikes')]):
    ax.bar(np.arange(4)+i*.36,d.return_pct,width=.36,color=colors[i],label=label)
ax.set(xticks=np.arange(4)+.18,xticklabels=one.horizon,xlabel='Days to close',ylabel='Return (%)')
ax.legend()
""",env)
    add_analysis(book,"Should we add more features?",
        "Each point shows how much M3 reduced the average squared probability error against one alternative. Positive values favor M3. Averaging across strikes first gives every film equal weight.",
        """
gate=json.loads(Path('data/phase6_ml_gate.json').read_text())
assert gate['run_id']==r['run_id']
tests=gate['probability_scores']['7']['available']
print(pd.DataFrame({k:tests[k] for k in ['brier','log_loss']}).round(6))
print(*gate['reasons'],sep='\\n')
fig,ax=plt.subplots(figsize=(8,3))
for i,(key,row) in enumerate(tests['brier_gain_vs_control'].items()):
    ax.hlines(i,*row['ci95'],color=colors[0],lw=3)
    ax.plot(row['mean'],i,'o',color=colors[1])
ax.set_yticks(range(4),['Midpoint','M2','Drop prior','Drop dispersion'])
ax.axvline(0,color='gray',lw=.8)
ax.set_xlabel('Reduction in Brier loss with M3, 95% weekly interval')
""",env)
    book.cells.append(nb.v4.new_markdown_cell("## Limits of the earlier $2,500 test\n\nThis earlier test counted losses only at settlement. The $10,000 performance study also values open positions each day. Historical prices cannot tell us how many contracts we could have bought. Compare order sizes with the quotes in the paper ledger."))
    publish(book,"phase6_independent_validation",rid)


if __name__ == "__main__":
    run_id=json.loads(Path("data/phase6.json").read_text())["run_id"]
    current(run_id)
    if sys.argv[1:] == ["--refresh-archive"]:
        for name in INTRO:
            refresh_archive(name, run_id)
    elif len(sys.argv)>1:
        for name in list(sys.argv[2:]) or INTRO:
            historical(Path(sys.argv[1]),name,run_id)
