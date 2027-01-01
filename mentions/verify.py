"""Audit the saved release and its raw inputs without network access."""
from hashlib import sha256
import json
import pandas as pd
from study import ROOT, OUT, RAW, read, series
from collect import markets, stamp
import sys
sys.path.insert(0,str(ROOT.parent/"scripts"))
from research_layout import notebook_path

def verify():
    d = pd.read_csv(OUT/'contracts.csv')
    x = pd.read_csv(OUT/'snapshots.csv')
    s = pd.read_csv(OUT/'tests.csv')
    assert d.ticker.is_unique and not x.duplicated(['ticker','h']).any()
    eligible = d[d.eligible]
    assert not eligible.duplicated(['broadcast','speaker','yes_sub_title']).any()
    assert all(stamp(r.open_time)<stamp(r.close_time)<=stamp(r.settlement_ts) for r in eligible.itertuples())
    assert all(float(m['settlement_value_dollars'])==float(m['result']=='yes')
               for m in markets().values() if m['result'] in ('yes','no'))
    assert x.reason.isin(['Quoted','Closed','No bar','No two-sided quote']).all()
    assert x.loc[x.eligible,'result'].isin(['yes','no']).all()
    assert not x[x.eligible].yes_sub_title.str.contains(r'Event does not qualify|\(\d+\+ times\)',case=False).any()
    assert len(s)==108 and s[['cohort','h','test']].duplicated().sum()==0
    assert set(d.loc[d.eligible,'ticker'])==set(x.loc[x.eligible,'ticker'])
    assert x[x.eligible].groupby('ticker').h.nunique().eq(3).all()
    assert (x.reason.eq('Quoted')==x.mid.notna()).all()
    fills = x.dropna(subset=['NO1'])
    assert (fills.bid>1).all()
    assert (fills.ask>fills.bid).all()
    for folder in ['live','archive','events']:
        for prefix in series:
            pages = list((RAW/folder).glob(prefix+'_*.json.gz'))
            assert pages and not read(RAW/folder/f'{prefix}_{len(pages)-1}.json.gz')['data'].get('cursor')
    dig = sha256()
    for f in sorted(RAW.rglob('*.json.gz')):
        dig.update(f.relative_to(RAW).as_posix().encode())
        dig.update(f.read_bytes())
    for name in ('M0','M0_5'):
        nb = json.loads((ROOT.parent/notebook_path(name)).read_text(encoding='utf8'))
        html = (ROOT.parent/notebook_path(name).with_suffix('.html')).read_text(encoding='utf8')
        assert 'data:image/png;base64,' in html and '<details>' in html and '<script' not in html
        assert 'x="nan"' not in html and 'y="nan"' not in html
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),name,'exec')
                assert cell['outputs']
                for obj in cell['outputs']:
                    assert next(iter(obj['data'].values())) in html
    manifest = dict(retrieved=read(RAW/'catalog.json.gz')['at'],host='external-api.kalshi.com',
        sha256=dig.hexdigest(),series=len(series),events=d.event_ticker.nunique(),
        contracts=len(d),eligible=int(d.eligible.sum()),broadcasts=d[d.eligible].broadcast.nunique(),
        bars=len(list((RAW/'bars').glob('*.json.gz'))),tested=len(s),
        cohort_results=json.loads(s.to_json(orient='records',double_precision=12)))
    (ROOT/'results.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print({k:v for k,v in manifest.items() if k!='cohort_results'})

if __name__=='__main__': verify()

