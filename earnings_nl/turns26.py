"""Extract only the dialogue section from the verified, research-only snapshot."""
import re
from earnings_nl.acquire26 import PARQUET,verify
from earnings_nl.fresh import extract
NAME=re.compile(r"^[\w. ’'\-(),&]{2,65}:$")
def turns(text):
    header=re.search(r'(?im)^\s*full conference call transcript\s*$',text)
    if not header:return []
    result=[]
    for s in text[header.end():].splitlines():
        s=s.strip()
        if not s:continue
        if NAME.fullmatch(s):
            result.append(dict(speaker=s[:-1],text=''))
        elif result:
            result[-1]['text']+=' '+s
    # The moderator is sometimes named rather than tagged as operator.
    for i,r in enumerate(result):
        if i>=2 and re.search(r'\b(first question|our next question|your first question)\b',r['text'][:180],re.I):
            if r['speaker'] not in {t['speaker'] for t in result[:i]}:
                name=r['speaker']
                for t in result[i:]:
                    if t['speaker']==name:t['speaker']='Operator'
            break
    return result

def rows():
    import duckdb
    verify()
    db=duckdb.connect(config={'threads':2,'memory_limit':'1GB'})
    q=db.execute("""select ticker,call_date,transcript,id,scraped_at from read_parquet(?)
        where call_date>'2025-05-15'""",[str(PARQUET)])
    while batch:=q.fetchmany(100):
        for ticker,day,text,uid,scraped in batch:
            if not scraped or str(scraped)[:10]>'2026-05-13':continue
            yield (ticker or '').upper(),str(day)[:10],turns(text or ''),uid
if __name__=='__main__':extract(rows(),'Rogersurf')
