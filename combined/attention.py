"""Public, daily user views. Fixed topic mapping from early earnings vocabulary."""
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from datetime import datetime,timezone
import sys,json,time,gzip
import pandas as pd
import numpy as np

CACHE=Path(__file__).parent/'raw/views'
MAP={
'tariff':'Tariff','china':'China','supply chain':'Supply_chain','dividend':'Dividend',
'automation':'Automation','inventory':'Inventory','inflation':'Inflation',
'nvidia':'Nvidia','trump':'Donald_Trump','revenue':'Revenue','buyback':'Share_repurchase',
'ai / artificial intelligence':'Artificial_intelligence','ai':'Artificial_intelligence',
'artificial intelligence':'Artificial_intelligence','waymo':'Waymo','microsoft':'Microsoft',
'innovation':'Innovation','recession':'Recession','sustainability':'Sustainability',
'data center':'Data_center','operating margin':'Operating_margin','openai':'OpenAI',
'debt':'Debt','blockchain':'Blockchain','amazon':'Amazon_(company)','europe':'Europe',
'privacy':'Privacy','market share':'Market_share','advertising':'Advertising',
'regulation':'Regulation','black friday':'Black_Friday_(shopping)',
'e-commerce / ecommerce':'E-commerce','ecommerce':'E-commerce','e-commerce':'E-commerce',
'cloud':'Cloud_computing','subscription':'Subscription_business_model',
'streaming':'Streaming_media','competition':'Competition_(economics)',
'shutdown / shut down':'Government_shutdown_in_the_United_States',
'regulator / regulatory / regulation':'Regulation','buyback / buy back':'Share_repurchase'}
def collect():
    CACHE.mkdir(exist_ok=True,parents=True)
    for title in sorted(set(MAP.values())):
        p=CACHE/(title+'.json.gz')
        if p.exists():continue
        url='https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user/'+quote(title,safe='')+'/daily/20241201/20261228'
        for attempt in range(3):
            time.sleep(1+attempt*4)
            try:
                r=json.load(urlopen(Request(url,headers={'User-Agent':'MentionsStudy/1.0 (historical language research; Python urllib)'}),timeout=25))
                print(title,len(r['items']),flush=True)
                with gzip.open(p,'wt') as f:
                    json.dump(dict(at=datetime.now(timezone.utc).isoformat(),url=url,items=r['items']),f)
                break
            except OSError as e:
                print(title,e,flush=True)
                if isinstance(e,HTTPError) and e.code in (403,404):break
def benchmark(d):
    daily={}
    for p in CACHE.glob('*.gz'):
        with gzip.open(p,'rt') as f:
            a=json.load(f)['items']
        v=pd.Series({pd.Timestamp(t['timestamp'][:8],tz='UTC'):t['views'] for t in a}).sort_index().asfreq('D')
        daily[p.name[:-8]]=np.log((v.rolling(7).mean()+1)/(v.shift(7).rolling(28).mean()+1)).clip(-3,3)
    x=d[d.domain.eq('Earnings') & d.term.isin(MAP)].copy()
    x['article']=x.term.map(MAP)
    x['through']=x.opened.dt.normalize()-pd.Timedelta(days=3)
    x['attention']=[daily.get(t,{}).get(k,np.nan) for t,k in zip(x.article,x.through)]
    return x[['ticker','article','through','attention']]
if __name__=='__main__':collect()
