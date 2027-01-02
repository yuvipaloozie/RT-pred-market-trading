"""Reconstruct a listing clock from the archive. Keep labels outside the signal frame."""
from optimism.quotes import *
import numpy as np
import pandas as pd
from bisect import bisect_left
P=ROOT/'processed'
P.mkdir(exist_ok=True)
END=pd.Timestamp('2026-12-28',tz='UTC')
H=[1,3,6,12,24]
def domain(s):
    k=s[2:].replace('MENTION','')
    if k.startswith(('EARNINGS','EARNIGNS','EARN')) or k in 'BRKEM BRK'.split():return 'Earnings'
    if k in 'TRUMPDURATION TRUMPLATE LEAVITTDURATION LEAVITTLATE FEDDURATION MVESINGLE MVESSINGLE ANVCD'.split():return 'Other format'
    if k in 'WALLER WARSH POWELL JPOW MIRAN FOMCTONE FEDGOV FED ECB BOWMAN'.split():return 'Monetary policy'
    if k in 'WO WNBA WC WBC UEFA NHL NFL NCAA NCAAB NBA NASCAR MLB FURY FIGHT EPL ATP ATHLETE TNF SNF SHAQ SB SASMITH NBAFINALS NADAL MM MARMADUNCSDS LEBRON INFANTINO GAMEDAY CFB BARKLEY'.split():return 'Sports'
    if k in 'STATEMENTCOUNTSWIFTTRUMP COMMENTSWIFTRUMP ZIWE VIEW THREADGUY SWIFT SURVIVOR SOUTHPARK SNOOP SNL ROGAN PEARLMAN OSCAR MRBEAST MINAJ MAHER LOVEISL LATENIGHT KIMMEL KARDASHIAN HART GREENDAY GOLDEN GLASER GILLISESPYS ENT DWTS DRAKE DOGSHOW DILLON CULTURE COLBERT CMA CENA BB BACHELORETTE AWARD BIEBER MELANIA'.split():return 'Entertainment'
    if k in 'ZAKARIA WORLDNEWS WATTERS THEBEAT SPECIALREPORT NEWSNATION MTP LASTWORD LASTWORDCOUNT INGRAHAM GUTFELD FTN FOXSAT FOXNEWS FNS CUOMO COOPER CARLSON CANDACE BONGINO BANNON ACOOPER 60MIN MADDOW HANNITY PSAKI THEWEEKNIGHT ALLIN TBPN'.split():return 'Media'
    if k in 'ZUCK ZM WWDC WMT WEF WDAY WALES VZ VLADTENEV UBER TSLA SPOT SPCX SNOW RDDT PORTNOY ORCL NVDA NBIS MSFT META MCD GOOGL FINK FIG ELLISON DIMON CRM CAT BA ARMSTRONG APPLE AMODEI ALTMAN ALTHOFF ADBE ACKMAN ABNB NADELLA LUCKEY GRIFFIN ELON MRVL JENSEN KARP BENIOFF'.split():return 'Business'
    if k in 'PERSON SHIRLEY'.split() or not k:return 'Mixed'
    return 'Public affairs'
def inventory():
    cat=catalog()
    a=[]
    for s in sorted(cat):
        for feed in ('archive','live'):
            cursor=''
            for i in range(1000):
                p=sources(s)/feed/f'{s}_{i}.json.gz'
                ob=c.read(p)
                q=parse_qs(urlsplit(ob['url']).query)
                assert q['series_ticker']==[s] and q.get('cursor',[''])[0]==cursor
                for m in ob['data']['markets']:
                    t=m['ticker']
                    assert t.split('-')[0]==s
                    a.append((s,feed,t,m['event_ticker'],m['open_time'],m['close_time'],m.get('settlement_ts'),m.get('result'),ob['at']))
                cursor=ob['data'].get('cursor')
                if not cursor:break
    u=pd.DataFrame(a,columns='series feed ticker event opened closed known result fetched'.split())
    assert u.groupby('ticker').event.nunique().max()==1
    u=u.drop_duplicates('ticker',keep='last').copy()
    for k in 'opened closed known fetched'.split():u[k]=pd.to_datetime(u[k],utc=True,format='mixed')
    u['domain']=u.series.map(domain)
    u['hash']=u.ticker.map(rank)
    u['token']=u.ticker.str.rsplit('-',n=1).str[-1]
    u['speech']=u.domain.ne('Other format') & u.token.ne('NQE')
    u['slot']=u[u.speech].sort_values('hash').groupby(['event','opened']).cumcount()+1
    u['slot']=u.slot.fillna(0).astype(int)
    u['extension']=u.series.map(lambda s:cat[s]['category']!='Mentions')
    u['start']=u.groupby('event').opened.transform('min')
    u['week']=(u.start.dt.normalize()-pd.to_timedelta(u.start.dt.weekday,unit='D')).dt.strftime('%Y-%m-%d')
    u['siblings']=u.groupby('event').opened.rank(method='max').astype(int)
    # Ticker fragments are immutable but ambiguous. Never use revised subtitles.
    times=defaultdict(list)
    for r in u[u.speech].sort_values('opened').itertuples():times[r.token].append(r.opened)
    day=pd.Timedelta(days=30)
    u['attention']=[bisect_left(times[r.token],r.opened)-bisect_left(times[r.token],r.opened-day) for r in u.itertuples()]
    u['prior']=[bisect_left(times[r.token],r.opened) for r in u.itertuples()]
    u['y']=u.result.map({'yes':100.,'no':0.}).where(u.known<END)
    sc=pd.DataFrame([dict(series=s,title=y['title'],domain=domain(s),category=y['category'],feed_root=sources(s).parent.name) for s,y in cat.items()])
    sc.join(u.groupby('series').size().rename('contracts'),on='series').fillna(0).to_csv(P/'series.csv',index=False)
    return u.sort_values(['opened','ticker']).reset_index(drop=True)
def price(b,side,field='close'):
    x=b.get('yes_'+side) or {}
    return round(100*float(x.get(field+'_dollars') or x.get(field) or 'nan'),5)
def extract(u):
    paths=cache()
    con=db()
    con.execute('begin')
    available={t for t, in con.execute('select ticker from bars')}
    rows=[]
    for r in u.itertuples():
        t=r.ticker
        if t in paths:ob=c.read(paths[t])
        elif t in available:ob=json.loads(gzip.decompress(con.execute('select payload from bars where ticker=?',(t,)).fetchone()[0]))
        else:continue
        q=parse_qs(urlsplit(ob['url']).query)
        assert ob['data'].get('ticker',t)==t and q['period_interval']==['60']
        start=int(r.opened.timestamp())
        if int(q['start_ts'][0])>start or int(q['end_ts'][0])<start+90000:continue
        bars={b['end_period_ts']:b for b in ob['data']['candlesticks']}
        for h in H:
            end=int(r.opened.ceil('h').timestamp())+3600*h
            b=bars.get(end,{})
            nxt=bars.get(end+3600,{})
            rows.append((t,h,end,bool(b),price(b,'bid'),price(b,'ask'),float(b.get('volume_fp',b.get('volume')) or 0),price(nxt,'bid'),price(nxt,'ask'),price(nxt,'bid','high')))
    con.close()
    a=pd.DataFrame(rows,columns='ticker h bar observed bid ask flow later later_ask high'.split())
    a['bar']=pd.to_datetime(a.bar,unit='s',utc=True)
    u['download']=u.ticker.isin(a.ticker)
    return a
def features(u,a):
    keys='ticker event series domain opened start week token slot hash extension speech siblings attention prior'.split()
    z=a[['ticker','h','bar','observed','bid','ask','flow']].merge(u[keys],on='ticker',validate='m:1')
    z['decision']=z.bar+pd.Timedelta(minutes=1)
    z['mid']=(z.bid+z.ask)/2
    z['width']=z.ask-z.bid
    z['valid']=z.bid.gt(0)&z.ask.lt(100)&z.width.gt(0)
    z['band']=pd.cut(z.mid,range(0,101,10),right=False,labels=[f'{k:02}–{k+10}' for k in range(0,100,10)]).astype('str')
    z['liquidity']=pd.cut(z.width,[0,3,10,25,100],labels=['01–03','04–10','11–25','26+']).astype('str')
    z['month']=z.decision.dt.strftime('%Y-%m')
    z['repeat']=np.select([z.prior.eq(0),z.attention.eq(0),z.attention.lt(5)],['New','Dormant','1–4 recent'],'5+ recent')
    z['active']=np.where(z.flow>0,'Traded','No prints')
    z['breadth']=np.where(z.siblings<=10,'≤10',np.where(z.siblings<=20,'11–20','21+'))
    z['salient']=np.where(z.token.isin('AI AINT CHAT GPT OPEN NVDA INFL TARI TRUM CRYP BITC'.split()),'Watch list','Other codes')
    return z
def fees(cost):
    return np.ceil(7*cost*(100-cost)/10000-1e-10)
def outcomes(u,a,z):
    z=z.merge(u[['ticker','closed','known','y']],on='ticker',validate='m:1').merge(a[['ticker','h','later','later_ask','high']],on=['ticker','h'],validate='1:1')
    # A posted sibling result ends new risk in this event. No countdown to an unknown end.
    z['first_post']=z.event.map(u.groupby('event').known.min())
    z['live']=(z.decision<END)&(z.decision<z.closed)&(z.first_post.isna()|(z.decision<z.first_post))
    z['score']=z.live & z.valid & z.y.notna()
    z['gap']=z.mid-z.y
    z['half']=z.width/2
    cost=(101-z.bid).clip(upper=100)
    z['fee']=fees(cost)
    z['slip']=cost-(100-z.bid)
    z['net']=100-z.y-cost-z.fee
    z['yesnet']=z.y-(z.ask+1).clip(upper=100)-fees((z.ask+1).clip(upper=100))
    return z
def prepare():
    u=inventory()
    a=extract(u)
    assert not a.duplicated(['ticker','h']).any()
    u.to_csv(P/'inventory.csv.gz',index=False)
    a.to_csv(P/'bars.csv.gz',index=False)
    print(len(u),u.event.nunique(),u.download.sum(),u.slot.eq(1).sum(),u[u.slot==1].download.mean())
if __name__=='__main__':prepare()
