"""Inventory all venue Mentions and ticker extensions. Never filter by outcome."""
from combined.acquire import CAT,c,inventory
from pathlib import Path
import sys,hashlib
ROOT=Path(__file__).resolve().parent
c.RAW=ROOT/'raw'
# Broad title screen of mention/mentioned/say/says/said/utter. Exclude a song title.
EXTRA={'KXWHBRIEFINGEY','KXWHBRIEFING','KXVANCEINGRAHAM','KXSTATEMENTCOUNTSWIFTTRUMP','KXCOMMENTSWIFTRUMP'}
def catalog():
    return {s['ticker']:s for s in c.read(CAT)['data']['series'] if 'Mentions' in (s.get('categories') or []) or s['category']=='Mentions' or 'MENTION' in s['ticker'] or s['ticker'] in EXTRA}
def sources(s):
    for r in ['combined','mentions','optimism']:
        folder=ROOT.parent/r/'raw'
        if (folder/'archive'/f'{s}_0.json.gz').exists() and (folder/'live'/f'{s}_0.json.gz').exists():return folder
    return c.RAW
def markets():
    ms={}
    for s in sorted(catalog()):
        for feed in ('archive','live'):
            for i in range(1000):
                f=sources(s)/feed/f'{s}_{i}.json.gz'
                body=c.read(f)['data']
                for m in body['markets']:
                    assert m['ticker'].split('-')[0]==s
                    ms[m['ticker']]=dict(m,series=s,feed=feed)
                if not body.get('cursor'):break
    return ms
if __name__=='__main__':
    ss=[s for s in sorted(catalog()) if sources(s)==c.RAW]
    c.run(inventory,ss)
    print(len(markets()))
