"""Retrospective festival proxy only. No contemporaneous verification of reviews."""
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/backfill"
SOURCE = (ROOT / "scripts/build_scaled_pit_corpus.py").read_text(encoding="utf8")
PATTERN = re.compile("".join(re.findall(r'r"([^"]+)"', SOURCE.split("FESTIVAL_PATTERNS = re.compile(",1)[1].split("flags=",1)[0])), re.I)
assert PATTERN.search("Sundance Film Festival")
ALIASES = {"STA":"The Mandalorian and Grogu", "PIN":"Pinocchio: Unstrung",
           "BIL":"Billie Eilish – Hit Me Hard and Soft: The Tour (Live in 3D)",
           "RUN":"Runner (2026 American film)",
           "STR":"The Strangers: Chapter 3"}


def fetch(titles):
    params = dict(action="query",titles="|".join(titles),prop="revisions",rvprop="ids|content",
                  rvslots="main",redirects=1,format="json",formatversion=2)
    req = Request("https://en.wikipedia.org/w/api.php?"+urlencode(params),
                  headers={"User-Agent":"RTQuantResearch/1.0 (https://github.com/yuvipaloozie/RT-pred-market-trading)"})
    for i in range(3):
        try:
            with urlopen(req, timeout=14) as resp:
                data = json.load(resp)["query"]
            break
        except Exception as err:
            print(err, flush=True)
            if i == 2:
                return {}
            time.sleep(i+1)
    redirects = {r["from"]:r["to"] for k in ("normalized","redirects") for r in data.get(k,[])}
    pages = {p["title"]:p for p in data["pages"] if p.get("revisions")}
    results = {}
    for title in titles:
        target = title
        for _ in range(4):
            target = redirects.get(target,target)
        if target not in pages:
            continue
        rev = pages[target]["revisions"][0]
        text = rev["slots"]["main"]["content"]
        if not re.search(r"\{\{\s*Infobox\s+film",text,re.I) or "2026" not in text[:5000]:
            continue
        release = re.search(r"==\s*Release\s*==(.{0,2500})",text,re.I|re.S)
        match = PATTERN.search(text[:3500]+"\n"+(release[1] if release else ""))
        note = ("Matched "+match[0]) if match else "No listed marker in lead or release excerpt"
        results[title] = dict(flag=int(bool(match)),source="https://en.wikipedia.org/wiki/"+quote(target.replace(" ","_"))+"?oldid="+str(rev["revid"]),
                              note=f"{target}. {note}. Retrospective proxy.")
    return results


def main():
    directory = DATA/"kalshi"
    markets = json.loads((directory/"missing_markets.json").read_text(encoding="utf8"))
    markets += [m for m in json.loads((directory/"markets.json").read_text(encoding="utf8"))
                if (m.get("settlement_ts") or "").startswith("2026-10")]
    names = {m["event_ticker"]:m["title"].split(" Rotten Tomatoes")[0] for m in markets if m["event_ticker"].startswith("KXRT-")}
    names["KXRTPRIMATE"] = "Primate"
    result = {}
    for i in range(0,len(names),9):
        group = list(names)[i:i+9]
        titles = {}
        for key in group:
            name = ALIASES.get(key[5:],names[key])
            titles[key] = [name+s for s in (" (2026 film)"," (2025 film)"," (film)","")]
        pages = fetch([t for opts in titles.values() for t in opts])
        for key,opts in titles.items():
            result[key] = next((pages[t] for t in opts if t in pages),
                               dict(flag=None,source="data/backfill/kalshi/markets.json",note=names[key]+". Article unresolved."))
            print(key,result[key]["flag"],result[key]["note"],flush=True)
        time.sleep(.5)
    (DATA/"festivals.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
