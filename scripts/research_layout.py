"""Paths and presentation shared by the research reports."""
from pathlib import Path
from posixpath import relpath
if __package__:
    from .export_notebooks_html import CSS
else:
    from export_notebooks_html import CSS

SHARED = "00_shared_eda"
RT = "01_rotten_tomatoes"
MENTIONS = "02_mentions"
SUBMARKET = MENTIONS + "/00_submarket_eda"
EARNINGS = MENTIONS + "/02_earnings_base_rate"
COMBINED = MENTIONS + "/01_combined_research"
# Keys are the original study identifiers used by the data and publishing scripts.
# Each entry has a folder, notebook filename stem, display title and original phase.
BOOKS = {
    "phase0_5_cross_vertical_screener": (SHARED, "eda_01_market_screen", "Cross-market screen", "0.5"),
    "phase0_5b_companion_verticals_eda": (SHARED, "eda_02_trading_costs", "Trading costs by market", "0.5b"),
    "phase0_rt_market_audit": (RT, "rt_01_market_audit", "Film market audit", "0"),
    "phase1_2_distributional_model": (RT, "rt_02_score_forecasts", "Score forecasts", "1–2"),
    "phase2b_baserate_v2_research": (RT, "rt_03_base_rates", "Film base rates", "2b"),
    "phase3_trading_validation_stress_tests": (RT, "rt_04_trading_tests", "Trading and stress tests", "3"),
    "phase6_independent_validation": (RT, "rt_05_independent_validation", "Independent validation", "6"),
    "M0": (SUBMARKET, "em_01_market_inventory", "Market inventory", "M0"),
    "M0_5": (SUBMARKET, "em_02_pricing_and_execution", "Pricing and execution", "M0.5"),
    "MN1": (COMBINED, "mn_01_market_audit", "Market audit", "MN1"),
    "MN2": (COMBINED, "mn_02_probability_models", "Probability models", "MN2"),
    "MN3": (COMBINED, "mn_03_language_and_attention", "Language and attention", "MN3"),
    "MN4": (COMBINED, "mn_04_trading_tests", "Trading tests", "MN4"),
    "MN5": (COMBINED, "mn_05_validation", "Chronological validation", "MN5"),
    "EB1": (EARNINGS, "eb_01_language_corpus", "Language and corpus coverage", "EB1"),
    "EB2": (EARNINGS, "eb_02_probability_models", "Base Rate V2 and attention", "EB2"),
    "EB3": (EARNINGS, "eb_03_validation", "Earnings validation and trading", "EB3"),
    "NL1": (MENTIONS+"/03_earnings_replication", "nl_01_speaker_history", "Speaker history and mention counts", "NL1"),
    "NL2": (MENTIONS+"/03_earnings_replication", "nl_02_price_conditioning", "Language and price calibration", "NL2"),
    "NL3": (MENTIONS+"/03_earnings_replication", "nl_03_order_replay", "First signals and execution", "NL3"),
    "OT1": (MENTIONS+"/04_optimism_tax", "ot_01_market_structure", "Mention market structure", "OT1"),
    "OT2": (MENTIONS+"/04_optimism_tax", "ot_02_calibration", "YES calibration and costs", "OT2"),
    "OT3": (MENTIONS+"/04_optimism_tax", "ot_03_conditional_optimism", "Conditional optimism", "OT3"),
    "OT4": (MENTIONS+"/04_optimism_tax", "ot_04_price_evolution", "Price evolution", "OT4"),
    "OT5": (MENTIONS+"/04_optimism_tax", "ot_05_execution", "NO execution and stress tests", "OT5"),
    "OT6": (MENTIONS+"/04_optimism_tax", "ot_06_validation", "Walk-forward validation", "OT6"),
    "MP1": (MENTIONS+"/05_point_in_time", "mp_01_lifecycle_prices", "Lifecycle pricing coverage", "MP1"),
    "MP2": (MENTIONS+"/05_point_in_time", "mp_02_event_clocks", "Historical event clocks", "MP2"),
    "MP3": (MENTIONS+"/05_point_in_time", "mp_03_train_validation_test", "Chronological model evaluation", "MP3"),
}
TRACKS = {SHARED: "Shared EDA", RT: "Rotten Tomatoes", MENTIONS: "Mentions"}


def notebook_path(stem):
    folder, name, _, _ = BOOKS[stem]
    return Path("notebooks") / folder / (name + ".ipynb")


def book_id(stem):
    prefix, number, _ = BOOKS[stem][1].split("_", 2)
    return f"{prefix.upper()}-{number}"


def report_path(stem):
    return notebook_path(stem).with_suffix(".html")


def track(stem):
    return BOOKS[stem][0].split("/")[0]


def siblings(stem):
    return [key for key in BOOKS if track(key) == track(stem)]


def href(stem, target):
    return relpath(Path(target).as_posix(), notebook_path(stem).parent.as_posix())


def first_in(folder):
    return next(k for k in BOOKS if track(k) == folder)


def intro_links(stem):
    items = [f"**{book_id(stem)} · {TRACKS[track(stem)]}**",
             f"[All notebooks]({href(stem, 'notebooks/README.md')})",
             f"[Reading guide]({href(stem, 'research_guide.html')})"]
    group = siblings(stem)
    i = group.index(stem)
    for j, label in [(i-1, "Previous"), (i+1, "Next")]:
        if 0 <= j < len(group):
            key = group[j]
            items.append(f"[{label} · {book_id(key)}]({href(stem, notebook_path(key))})")
    for folder, label in TRACKS.items():
        if track(stem) != folder:
            items.append(f"[{label}]({href(stem, notebook_path(first_in(folder)))})")
    return " · ".join(items)


def top_bar(stem):
    guide = href(stem, "research_guide.html")
    items = [f'<a href="{guide}">All notebooks</a>']
    for key in siblings(stem):
        if key == stem:
            items.append(f'<strong aria-current="page">{book_id(key)}</strong>')
        else:
            items.append(f'<a href="{href(stem, report_path(key))}" title="{BOOKS[key][2]}">{book_id(key)}</a>')
    return (f'<div class="top-bar"><span class="brand">{TRACKS[track(stem)]}</span>'
            f'<nav aria-label="Notebook order">{" ".join(items)}</nav></div>')


def report_links(stem):
    links = []
    for folder, label in TRACKS.items():
        target = href(stem, report_path(first_in(folder)))
        links.append(f'<a href="{target}">{label}</a>')
    return '<nav class="chapters" aria-label="Market pipelines">' + ''.join(links) + '</nav>'


def prepare_book(book,stem):
    first = next(c for c in book["cells"] if c["cell_type"]=="code")
    source = "".join(first["source"])
    marker = "if Path.cwd().name == 'notebooks':"
    nested = "if Path.cwd().parent.name == 'notebooks':\n    os.chdir('../..')\n"
    if nested not in source:
        if marker not in source:
            raise ValueError(f"Missing working directory setup for {stem}")
        first["source"] = source.replace(marker,nested+marker,1)
    header = book["cells"][0]
    header["source"] = "".join(header["source"]).replace(
        "[Start here](../research_guide.html) for a guide to the studies.",intro_links(stem))

REPORT_CSS = f"""{CSS}pre{{overflow:auto;font:13px/1.6 Consolas,monospace;padding:14px;background:#f6f8f9}}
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
"""



# These notes distinguish original discovery analyses from the Phase 6 replay.
TIMING_NOTES = {
    "phase0_5_cross_vertical_screener": "All seven non-film samples were screened on final volume and final close. Their rankings are retrospective. Film contracts came from a separate collector.",
    "phase0_5b_companion_verticals_eda": "The opening comparison inherits the shared selection filters. The archived fallback also uses 19 quotes after their target times.",
    "phase0_rt_market_audit": "The opening chart uses Phase 6 quotes. The original study includes final-volume groups and assumed quotes. Use these for description only.",
    "phase1_2_distributional_model": "Archived forecasts use unsettled labels. At T−7, enforcing settlement in the calibration alone changes 117 of 279 probabilities. RT-05 refits on settled films. These archived predictions do not feed the three accounts.",
    "phase2b_baserate_v2_research": "The ensemble was chosen on the evaluation sample. Release-date training can also use outcomes unavailable at entry. Use RT-05 for the separate walk-forward forecast comparison.",
    "phase3_trading_validation_stress_tests": "The opening comparison uses Phase 6. The archived replay credited proceeds too soon on 31 of 40 T−14 trades. Use RT-05 section 30 for the three reconciled accounts.",
    "phase6_independent_validation": "We refit the model in time order and checked all three $10,000 accounts against the underlying quotes and settlements. Section 30 tests older quotes, schedule conflicts and smaller fills. Historical review counts and order depth remain unverified."
}


def timing_note(stem):
    if stem not in TIMING_NOTES:
        return ""
    return ('<p><strong>Timing audit.</strong> ' + TIMING_NOTES[stem]
            + ' <a href="../../research_guide.html#timing-audit">Review the evidence</a>.</p>')
