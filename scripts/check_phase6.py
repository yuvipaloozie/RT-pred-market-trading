"""Fail on stale published results, future observations or inconsistent accounting."""
import base64
import hashlib
from collections import defaultdict
from math import ceil
import json
from pathlib import Path

import duckdb

if __package__:
    from .research_layout import BOOKS, SHARED, RT, notebook_path, report_path
else:
    from research_layout import BOOKS, SHARED, RT, notebook_path, report_path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def check_variants(rid, study="variants"):
    report = read(f"data/{study}.json")
    assert report["phase6_run"] == rid and report["capital"] == 10000
    assert report["run_id"] in report_path("phase6_independent_validation").read_text(encoding="utf8")
    for path, digest in report["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    count = {"sizing":28, "veto":24, "variants":16}[study]
    assert len(report["trades"]) == len(report["results"]) == count
    if study == "sizing":
        reference = read("data/veto.json")["trades"]
        assert len(report["comparisons"]) == 24
    elif study == "veto":
        reference = read("data/variants.json")["trades"]
        assert len(report["comparisons"]) == 20
    for item in report["results"]:
        h, strategy = item["horizon"], item["strategy"]
        trades = report["trades"][f"{h}-{strategy}"]
        decisions = report["decisions"][str(h)]
        if study == "sizing":
            assert item["contracts"] == item["requested"]
            original = reference[f"{h}-A"]
            chosen = {t["event_id"]:t["ticker"] for t in original}
            fractions = {d["event_id"]:d["fractions"][strategy] for d in decisions}
            for t, a in zip(trades, original):
                assert all(t[k] == a[k] for k in ("ticker","entry_ts","label_ts","price","win"))
                assert t["fraction"] == fractions[t["event_id"]]
                if strategy == "A":
                    assert all(t[k] == a[k] for k in ("qty","stake","pnl","equity"))
        elif study == "veto":
            assert item["contracts"] == item["requested"]
            assert {d["ticker"] for d in decisions} == {t["ticker"] for t in reference[f"{h}-A"]}
            k = item["threshold"]
            chosen = {d["event_id"]:d["ticker"] for d in decisions
                      if k is None or d["model"] == "cold_start"
                      or 100*(d["cost"]-d["fundamental_no"]) <= k+1e-7}
            assert len(chosen) + item["missed_wins"] + item["avoided_losses"] == len(decisions)
        else:
            chosen = {d["event_id"]:d["ticker"] for d in decisions if d[strategy]}
        assert len(trades) == item["n_trades"] == len(chosen)
        assert chosen == {t["event_id"]:t["ticker"] for t in trades}
        balance = 1000000
        for t in trades:
            assert t["side"] == "NO" and 0 < t["qty"] <= item["depth"]
            assert t["entry_ts"] < t["label_ts"]
            cost = round(t["stake"] * 100)
            assert cost == round((t["price"]+t["fee"])*t["qty"]*100)
            profit = t["win"] * t["qty"] * 100 - cost
            assert profit == round(t["pnl"] * 100)
            balance += profit
            assert balance == round(t["equity"] * 100)
            settled = 10000 + sum(x["pnl"] for x in trades if x["label_ts"] < t["entry_ts"])
            locked = sum(x["stake"] for x in trades if x["entry_ts"] <= t["entry_ts"] <= x["label_ts"])
            limit = t["fraction"] if study == "sizing" else .03
            assert 0 < limit <= .03 and locked <= settled and t["stake"] <= limit*settled + 1e-8
        assert balance == round(item["ending_equity"] * 100)
    print(report["run_id"], count, "NO portfolios reconciled")


def check_dynamic(rid):
    data = read("data/dynamic.json")
    coverage = read("data/dynamic_inputs.json")
    assert data["phase6_run"] == rid and data["capital"] == 10000
    assert data["run_id"] in report_path("phase6_independent_validation").read_text(encoding="utf8")
    for report in (coverage, data):
        for path, digest in report["hashes"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    panel = "data/pit_store/dynamic_pure.parquet"
    assert coverage["parquet_sha256"] == data["hashes"][panel]
    rows = duckdb.read_parquet(panel).df()
    assert rows.event_id.nunique() == data["opportunities"] == coverage["events"]
    assert (rows.entry_ts-rows.snapshot_ts).between(0,86400).all()
    assert rows.p_s3.between(0,1).all() and not rows.rt_verified.any()
    for col in ("s3_train_ts","film_train_ts","max_train_ts","production_ts","wiki_ts"):
        assert (rows[col] < rows.entry_ts).all(), col
    quotes = {(r.ticker,r.entry_ts):r for r in rows.itertuples()}
    assert len(quotes) == len(rows)
    assert set(data["trades"]) == {"A1","A2","S3-1","S3-2","S3-L"}
    overlay = read("data/overlays.json")
    assert overlay["dynamic_run"] == data["run_id"] and overlay["phase6_run"] == rid
    assert overlay["run_id"] in report_path("phase6_independent_validation").read_text(encoding="utf8")
    assert overlay["metrics"] == read("data/overlay_metrics.json")
    for report in (overlay, overlay["metrics"]):
        for path,digest in report["hashes"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest, path
    assert overlay["metrics"]["parquet_sha256"] == overlay["hashes"]["data/pit_store/overlay_forecasts.parquet"]
    assert len(overlay["comparisons"]) == 9 and len(overlay["controls"]) == 4
    assert set(overlay["trades"]) == {"A2","Light","Half","Steps","S3-NO","S3-2"}
    for s in ("A2","Light","Half","Steps"):
        fields = ["event_id","ticker","entry_ts","label_ts","price","win"]
        if s == "A2":
            fields += ["qty","pnl","stake","equity"]
        assert [tuple(t[f] for f in fields) for t in overlay["trades"][s]] == [
            tuple(t[f] for f in fields) for t in data["trades"]["A2"]]
    for s in ("S3-NO","S3-price"):
        assert all(t["side"]=="NO" for t in (overlay["trades"]|overlay["control_trades"])[s])
    portfolios = [(r, data["trades"][r["strategy"]]) for r in data["results"]]
    portfolios.extend((r,overlay["trades"][r["strategy"]]) for r in overlay["results"])
    portfolios.extend((r,overlay["control_trades"][s]) for s,r in overlay["controls"].items())
    early = read("data/early.json")
    assert early["overlay_run"] == overlay["run_id"] and early["dynamic_run"] == data["run_id"]
    assert early["run_id"] in report_path("phase6_independent_validation").read_text(encoding="utf8")
    for path,digest in early["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest, path
    for key in ("A2","S3-NO"):
        assert early["trades"][key]==overlay["trades"][key]
    predictions = duckdb.read_parquet("data/pit_store/early_predictions.parquet").df()
    assert (predictions.last_label < predictions.entry_ts).all()
    assert not predictions.duplicated(["ticker","entry_ts"]).any()
    indexed = predictions.set_index(["ticker","entry_ts"])
    for key in ("T21","T30","Price"):
        for t in early["trades"][key]:
            record = indexed.loc[t["ticker"],t["entry_ts"]]
            assert t["side"]=="NO" and record.n_train == t["n_train"]
            if record.n_train < 20:
                assert t["predicted_yes"] is None
            else:
                p = t["price"]
                assert t["predicted_yes"]==record[key]
                assert 1-record[key]-p-.07*p*(1-p) >= .03-1e-9
    portfolios.extend((r,early["trades"][r["strategy"]]) for r in early["results"])
    for result, trades in portfolios:
        key = result["strategy"]
        films = defaultdict(list)
        balance = 1000000
        assert len(trades) == result["n_trades"]
        assert result["contracts"] == result["requested"]
        for t in trades:
            r = quotes[t["ticker"],t["entry_ts"]]
            assert r.embargo_proxy_ok and r.event_id == t["event_id"]
            assert 5 <= r.horizon_days == t["horizon_days"] <= 14
            assert r.entry_ts < t["label_ts"] == r.label_ts
            assert 0 < r.spread <= .060001
            p = round(100*(r.yes_ask if t["side"]=="YES" else 1-r.yes_bid))
            assert 35 <= p == round(t["price"]*100) <= 92
            qty = t["qty"]
            assert type(qty) is int and qty > 0
            fee = ceil(7*qty*p*(100-p)/10000)
            cost = p*qty+fee
            assert cost == round(t["stake"]*100) and fee == round(t["fee"]*100)
            win = int(bool(r.outcome_yes)==(t["side"]=="YES"))
            pnl = 100*qty*win-cost
            assert pnl == round(100*t["pnl"])
            balance += pnl
            assert balance == round(100*t["equity"])
            films[r.event_id].append(t)
        assert balance == round(result["ending_equity"]*100) and len(films)==result["films"]
        for legs in films.values():
            entry = legs[0]["entry_ts"]
            assert all(t["entry_ts"]==entry for t in legs)
            assert len(legs) <= (1 if key in ("A1","S3-1") else 2)
            equity = 10000+sum(t["pnl"] for t in trades if t["label_ts"]<entry)
            locked = sum(t["stake"] for t in trades if t["entry_ts"]<=entry<=t["label_ts"])
            assert locked <= equity+1e-8
            assert max(t["stake"] for t in legs) <= equity*.03+1e-8
            assert sum(t["stake"] for t in legs) <= equity*(.06 if key=="S3-L" else .03)+1e-8
    book = read(notebook_path("phase6_independent_validation"))
    pngs = [o["data"]["image/png"] for c in book["cells"] for o in c.get("outputs",[])
            if "image/png" in o.get("data",{})]
    for i,name in enumerate(("early_accuracy","early_returns","overlay_results","overlay_quality","dynamic_equity","dynamic_coverage",
                             "dynamic_entries","dynamic_comparisons","tear_events","tear_calendar",
                             "tear_frequency","tear_sides","risk_calibration","risk_thresholds",
                             "risk_sizing","risk_stress","risk_fills","exit_rules",
                             "exit_stops","exit_cash","exit_stress","exit_evidence",
                             "stop_range","stop_limits","stop_attribution")):
        assert Path(f"assets/{name}.png").read_bytes() == base64.b64decode(pngs[i])
    if __package__:
        from .read_tearsheets import load
    else:
        from read_tearsheets import load
    report = load(".")
    assert report["run_id"] in report_path("phase6_independent_validation").read_text(encoding="utf8")
    if __package__:
        from . import read_risk
    else:
        import read_risk
    assert read_risk.load(".")["run_id"] in report_path("phase6_independent_validation").read_text(encoding="utf8")
    if __package__:
        from . import read_exits
    else:
        import read_exits
    assert read_exits.load(".")["run_id"] in report_path("phase6_independent_validation").read_text(encoding="utf8")
    if __package__:
        from . import final_stops, stop_caps, ml_attribution
    else:
        import final_stops, stop_caps, ml_attribution
    html = report_path("phase6_independent_validation").read_text(encoding="utf8")
    for study in (final_stops, stop_caps, ml_attribution):
        assert study.load(".")["run_id"] in html
    audit = data["coverage"]
    assert audit["after_films"] == data["opportunities"]
    assert len(audit["months"]) == 9
    for month in audit["months"]:
        assert month["before"] <= month["after"] <= month["quoted"] <= month["events"]
        assert month["entered"] <= month["after"]
    print(data["run_id"], overlay["run_id"],early["run_id"],len(portfolios),"daily ledgers and 25 figures reconciled")


def check():
    run = read("data/phase6.json")
    rid = run["run_id"]
    check_variants(rid)
    check_variants(rid, "veto")
    check_variants(rid, "sizing")
    check_dynamic(rid)
    archive = Path("data/phase6")/rid
    assert read(archive/"summary.json") == run
    gate = read("data/phase6_ml_gate.json")
    assert gate["run_id"] == rid
    for path, digest in run["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    with duckdb.connect() as db:
        for name,digest in gate["parquet_sha256"].items():
            path = Path("data/pit_store")/name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
            assert not db.execute("""
                SELECT count(*) FROM read_parquet(?)
                WHERE NOT coalesce(snapshot_ts<=entry_ts AND max_train_ts<entry_ts
                    AND entry_ts<label_ts AND p_m2 BETWEEN 0 AND 1 AND p_m3 BETWEEN 0 AND 1,false)
            """,[str(path)]).fetchone()[0], name
    books = read(archive/"ledgers.json")
    assert books[f"{run['capital']}-{run['horizon']}-M3"]==run["trades"]
    for ladder, results in [(False,run["results"]),(True,run["two_strike"])]:
        for result in results:
            key = f"{result['capital']}-{result['horizon']}-{result['strategy']}"
            trades = books[key+("-ladder" if ladder else "")]
            assert len(trades)==result["n_trades"]
            equity = result["capital"]*100
            events = {}
            prior = 0
            for t in trades:
                assert t["entry_ts"]<t["label_ts"] and prior<=t["label_ts"]
                prior = t["label_ts"]
                assert 0<t["qty"]<=result["depth"] and type(t["qty"]) is int
                cost = round((t["price"]+t["fee"])*t["qty"]*100)
                assert cost==round(t["stake"]*100)
                pnl = t["win"]*t["qty"]*100-cost
                assert pnl==round(t["pnl"]*100)
                equity += pnl
                assert equity==round(t["equity"]*100)
                events.setdefault(t["event_id"],[]).append(t)
            assert equity==round(result["ending_equity"]*100)
            # Independently reconstruct cash at each entry from fills and payouts.
            for group in events.values():
                entry = group[0]["entry_ts"]
                assert len(group)<=(2 if ladder else 1)
                available = result["capital"]+sum(t["pnl"] for t in trades if t["label_ts"]<entry)
                assert sum(t["stake"] for t in group)<=available*.03+1e-7
                locked = sum(t["stake"] for t in trades if t["entry_ts"]<=entry<=t["label_ts"])
                assert locked<=available+1e-7
    published = [k for k, row in BOOKS.items() if row[0] in (SHARED, RT)]
    assert len(published) == 7
    for stem in published:
        path = notebook_path(stem)
        book = read(path)
        assert book["metadata"]["phase6_run"]==rid, path
        assert rid in report_path(stem).read_text(encoding="utf8"), path
        assert all(o["output_type"]!="error" for c in book["cells"] for o in c.get("outputs",[]))
    print(rid, len(books), "portfolios reconciled")


if __name__=="__main__":
    check()
