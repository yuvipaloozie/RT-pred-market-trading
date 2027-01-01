"""Historical phrase proxy. Transcript text stays in memory and never enters a report."""
import hashlib,re
from functools import lru_cache
import numpy as np
import pandas as pd
from combined.corpus import FILE
from combined.data import P,inventory

PUBLISHED=pd.Timestamp('2025-12-17T11:34:30Z')
@lru_cache(None)
def pattern(term):
    # Approximate the contract grammar conservatively. Do not stem or count substrings.
    alts=[r'\s+'.join(map(re.escape,t.strip().split())) for t in term.split('/') if t.strip()]
    return re.compile(r"(?<![\w-])(?:"+'|'.join(alts)+r")(?:s|['’]s)?(?![\w-])",re.I)

def extract(d,calls):
    out=[]
    for symbol,group in d[d.domain.eq('Earnings')].groupby('group'):
        data=calls[calls.symbol==symbol].sort_values('day')
        for r in group.itertuples():
            end=r.first.normalize()-pd.Timedelta(days=14)
            eligible=data[data.day<end].tail(4)
            flags=[int(bool(pattern(r.term).search(t))) for t in eligible.body]
            n=len(flags)
            out.append(dict(ticker=r.ticker,calls=n,hits=sum(flags),text_rate=(1+sum(flags))/(2+n),
                       recent_delta=(flags[-1]-np.mean(flags[:-1])) if n>=2 else 0,
                       latest=eligible.day.max(),public=r.first>=PUBLISHED))
    return pd.DataFrame(out)
if __name__=='__main__':
    import duckdb
    with FILE.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='9a305a1c4cbf6c4b0b9c8b98b242ea3de4dbe0ad43937dc54b56418629a17b31'
    d=inventory()[1]
    db=duckdb.connect(config={'threads':1,'memory_limit':'3GB','preserve_insertion_order':False})
    db.read_parquet(str(FILE)).create_view('calls')
    print(db.sql('describe calls').fetchall(),flush=True)
    print(db.sql('select min(date),max(date),count(*) from calls').fetchall(),flush=True)
    symbols=d[d.domain.eq('Earnings')].group.unique().tolist()
    calls=db.execute("""select symbol, cast(date as date) as day, array_to_string(list_transform(structured_content, lambda t: t.text), ' ') as body, company_name
        from calls where symbol in (select unnest(?)) and cast(date as date)>='2023-01-01'
        and length(body)>5000 qualify row_number() over
        (partition by symbol,cast(date as date) order by length(body) desc)=1""",[symbols]).df()
    calls['day']=pd.to_datetime(calls.day,utc=True)
    calls.drop(columns='body').to_csv(P/'sources.csv',index=False)
    print(calls.shape,calls.symbol.nunique(),flush=True)
    x=extract(d,calls)
    print(x.calls.value_counts(),flush=True)
    x.to_csv(P/'language.csv',index=False)


