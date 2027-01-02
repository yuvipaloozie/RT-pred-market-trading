"""Count language on the entire pinned archive, independent of issuer listings."""
import json,hashlib,re,os
from pathlib import Path
import numpy as np
import pandas as pd
from combined.corpus import FILE,REV
from combined.language import PUBLISHED
from combined.pipeline import load
from earnings_v2.revisions import ROOT
P=ROOT/'processed'
P.mkdir(exist_ok=True)
HASH='9a305a1c4cbf6c4b0b9c8b98b242ea3de4dbe0ad43937dc54b56418629a17b31'
# Fixed language tasks. No task weights, vocabulary mining or topic associations fitted on market outcomes.
TOPICS={
'pricing':'inflation|deflation|pricing|price increase|price increases|affordability|cost pressure|pricing power|price sensitivity|discount|promotion|promotional|margin pressure|higher prices|wage inflation|commodity|input costs|consumer spending|value proposition',
'macro':'recession|economy|economic|macro|macroeconomic|uncertainty|volatility|slowdown|consumer confidence|unemployment|headwind|tailwind|soft landing|gross domestic product|gdp|geopolitical|demand|weakness|resilience|government shutdown',
'capital':'dividend|buyback|share repurchase|capital allocation|capital expenditure|capex|return on capital|free cash flow|debt|leverage|cash flow|cash balance|balance sheet|liquidity|capital return|repurchase|shareholder|deleveraging|refinancing|capital investment',
'finance':'interest rate|federal reserve|yield|credit|deposit|loan|delinquency|mortgage|default|net interest income|banking|premium|insurance|underwriting|risk management|rate cut|provision|loss ratio|commercial real estate|portfolio',
'trade':'china|tariff|trade|export|import|trade policy|supply chain|manufacturing|factory|production|shipping|freight|logistics|shortage|backlog|supplier|capacity|inventory|lead time|localization|raw materials',
'regions':'europe|canada|mexico|asia|japan|brazil|india|middle east|iran|russia|ukraine|germany|united states|north america|latin america|international|domestic|emerging markets|foreign exchange|currency',
'computing':'ai|artificial intelligence|generative ai|machine learning|automation|technology|cloud|data center|semiconductor|chip|computing|infrastructure|software|hardware|server|nvidia|gpu|training|inference|digital transformation|advanced technology',
'platform':'advertising|digital|ecommerce|e-commerce|platform|subscription|streaming|content|engagement|user|internet|search|mobile|network|broadband|data|privacy|security|cybersecurity|social media|gaming',
'firms':'amazon|google|microsoft|apple|tesla|facebook|walmart|disney|samsung|intel|netflix|oracle|ibm|verizon|ford|toyota|visa|mastercard|paypal',
'retail':'retail|store|traffic|customer|consumer|holiday|black friday|shopping|delivery|product launch|loyalty|brand|marketing|food|restaurant|travel|experience|service|demand environment|luxury',
'strategy':'acquisition|merger|integration|partnership|partner|innovation|market share|competition|competitive|organic growth|long term|outlook|guidance|strategy|transformation|opportunity|expansion|synergy|divestiture|restructuring|strategic review',
'work':'employee|team|labor|workforce|headcount|job|hiring|layoff|talent|productivity|efficiency|cost savings|cost reduction|expense|compensation|salary|wage|culture|safety|execution',
'energy':'energy|oil|gas|natural gas|fuel|renewable|solar|wind|electricity|power|electric vehicle|battery|sustainability|climate|emissions|carbon|environment|drilling|pipeline|utility',
'health':'health|healthcare|patient|medical|drug|launch|clinical|trial|approval|fda|research|development|vaccine|hospital|treatment|obesity|therapy|cancer|disease|pharmaceutical',
'policy':'regulation|regulatory|tax|government|president|administration|policy|election|legislation|antitrust|litigation|court|settlement|compliance|investigation|congress|federal|sanction|license',
'accounts':'revenue|sales|profit|earnings|income|operating margin|gross margin|operating income|eps|ebitda|operating profit|net income|volume|growth|results|performance|quarter|fiscal year|record|adjusted|profitability'}
TASKS=sorted(set(t for terms in TOPICS.values() for t in terms.split('|')))
def market():
    d=load('history')
    return d[(d.domain=='Earnings') & (d.opened>=d['first'])].copy()
def matcher(keys):
    import ahocorasick
    a=ahocorasick.Automaton()
    d={}
    for i,key in enumerate(keys):
        for v in key.split(' / '):
            if not v:continue
            for form in (v,v+'s',v+"'s",v+'’s'):
                d.setdefault(' '+form+' ',set()).add(i)
    for word,items in d.items():a.add_word(word,tuple(items))
    a.make_automaton()
    return a
SEP=re.compile(r"[^\w’'\-]+")
def count(a,s,n):
    z=np.zeros(n,dtype=np.uint16)
    for _,ids in a.iter(' '+SEP.sub(' ',s.lower())+' '):
        for i in ids:z[i]+=1
    return z
def extract():
    import duckdb
    with FILE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    keys=sorted(set(market().term)|set(TASKS))
    a=matcher(keys)
    db=duckdb.connect(config={'threads':2,'memory_limit':'2GB','preserve_insertion_order':False})
    db.read_parquet(str(FILE)).create_view('calls')
    # Column scan in batches. Never persist transcript bodies or speaker names.
    cursor=db.execute("""select symbol, year, quarter, date,company_name,
        array_to_string(list_transform(structured_content, lambda t: t.text),' ') as body
        from calls""")
    meta=[];vectors=[];seen=0
    while batch:=cursor.fetchmany(200):
        for symbol,year,q,date,name,body in batch:
            seen+=1
            if not symbol or not body or len(body)<5000:continue
            meta.append((symbol,year,q,date[:10],name,len(body),hashlib.sha256(body.encode()).hexdigest()))
            vectors.append(count(a,body,len(keys)))
        if seen%2000==0:print(seen,flush=True)
    calls=pd.DataFrame(meta,columns=['symbol','year','quarter','day','name','chars','digest'])
    calls=calls.sort_values(['day','chars','digest'],ascending=[True,False,True]).drop_duplicates('digest').drop_duplicates(['symbol','day'])
    counts=np.stack(vectors)[calls.index]
    assert not calls.duplicated(['symbol','day']).any() and len(calls)==len(counts)
    calls.to_csv(P/'calls.csv',index=False)
    np.savez_compressed(P/'counts.npz',counts=counts,keys=np.array(keys))
    manifest=dict(source_rows=seen,usable=len(calls),symbols=calls.symbol.nunique(),tasks=len(TASKS),revision=REV,sha256=HASH,published=str(PUBLISHED),first=calls.day.min(),last=calls.day.max())
    (P/'corpus.json').write_text(json.dumps(manifest,indent=2))
    print(manifest)
if __name__=='__main__':extract()
