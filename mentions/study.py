"""Descriptive screen only. All timestamps in UTC."""
import re
import numpy as np
import pandas as pd
from collect import ROOT, RAW, markets, read, sample, series, stamp

OUT = ROOT/'processed'
OUT.mkdir(exist_ok=True)

def classify(m):
    title, key = m['title'], m['event_ticker']
    suffix = key.split('-',1)[1]
    if '||' in m['rules_primary']:
        return 'Incomplete rule', 'Survivor Season 50 Episode 3'
    match = re.search(r'Survivor Season \d+ (?:Episode \d+|Finale)',title)
    if match:
        return ('Survivor host' if 'Jeff Probst' in title else 'Survivor cast'), match[0]
    if 'Love Island USA' in title and 'Aftersun' not in title:
        return 'Love Island cast', title.split(' during ')[-1]
    if 'Saturday Night Live' in title or 'SNL ' in title:
        day = pd.to_datetime(re.search(r'\d\d[A-Z]{3}\d\d',suffix)[0],format='%y%b%d')
        unit = 'SNL '+str(day.to_period('W-SUN'))
        return ('SNL Update' if 'Weekend Update' in title else
                'SNL monologue' if 'monologue' in title else 'SNL 2025'), unit
    if 'MrBeast' in title and 'video' in title.lower():
        return 'MrBeast video', key
    if 'After Hours with James Corden' in title:
        return 'Corden', key
    if 'Stephen Colbert' in title:
        return 'Colbert guests','Colbert '+suffix
    if 'Jimmy Kimmel Live' in title and not title.startswith('What will Jimmy Kimmel'):
        return 'Kimmel guests', key
    if 'Jimmy Fallon' in title:
        return 'Fallon guests','Fallon '+suffix
    if 'Seth Meyers' in title:
        return 'Meyers guests','Meyers '+suffix
    if 'Oscar' in title and suffix.startswith('25'):
        return 'Oscars','Oscars 2025'
    return 'Inventory only',key

# Frozen by program and speaker scope before inspecting returns.
FOCUS = ['Survivor host','Survivor cast','Love Island cast','MrBeast video',
         'Corden','Colbert guests','Kimmel guests','SNL monologue','SNL 2025',
         'Fallon guests','Meyers guests','SNL Update']

def inventory():
    ms = markets()
    selected = {m['ticker'] for m in sample(ms)}
    events = {e['event_ticker'] for f in (RAW/'events').glob('*.gz') for e in read(f)['data']['events']}
    rows = []
    for m in ms.values():
        cohort,unit = classify(m)
        r = {k:m.get(k) for k in ('series','feed','event_ticker','ticker','title','yes_sub_title',
             'open_time','close_time','settlement_ts','result','status','rules_primary','rules_secondary')}
        r.update(cohort=cohort,broadcast=unit,sampled=m['ticker'] in selected,
                 indexed=m['event_ticker'] in events,volume=float(m.get('volume_fp') or 'nan'),
                 speaker=m['title'].partition(' say during ')[0].removeprefix('What will '))
        rows.append(r)
    d = pd.DataFrame(rows).sort_values(['open_time','ticker'])
    assert d.ticker.is_unique
    d['binary'] = d.result.isin(['yes','no'])
    d['occurrence'] = ~d.yes_sub_title.str.contains(r'Event does not qualify|\(\d+\+ times\)',case=False,na=False)
    d['eligible'] = d.cohort.isin(FOCUS) & d.binary & d.occurrence
    d['zero'] = d.volume.eq(0)
    d['yes'] = d.result.map({'yes':1,'no':0})
    d.to_csv(OUT/'contracts.csv',index=False)
    e = d.groupby('event_ticker').agg(series=('series','first'),title=('title','first'),
        indexed=('indexed','first'),broadcast=('broadcast','first'),contracts=('ticker','size'),
        binary=('binary','sum'),zero=('zero','sum'),opened=('open_time','min'),last_close=('close_time','max'))
    e.to_csv(OUT/'events.csv')
    idx = d.groupby('series').agg(events=('event_ticker','nunique'),contracts=('ticker','size'),
        binary=('binary','sum'),zero=('zero','sum'),sampled=('sampled','sum')).reindex(series,fill_value=0)
    idx.to_csv(OUT/'series.csv')
    pd.Series(sorted(events-set(e.index)),name='missing_market_event').to_csv(OUT/'unmatched.csv',index=False)
    return d,e,idx

def profit(ask,payout,slip):
    fill = round(ask+slip,6)
    if fill>=100: return np.nan
    return payout-fill-np.ceil(.0007*fill*(100-fill)-1e-10)

def snapshot(bars,start,close,h):
    end = ((start+3599)//3600+h)*3600
    if end>=close: return dict(reason='Closed')
    bar = next((b for b in bars if b['end_period_ts']==end),None)
    if not bar: return dict(reason='No bar')
    bid,ask = [float((bar.get(k) or {}).get('close') or 'nan')*100 for k in ('yes_bid','yes_ask')]
    if not 0<bid<ask<100: return dict(reason='No two-sided quote')
    return dict(reason='Quoted',decision=end,bid=bid,ask=ask,flow=float(bar['volume']),
                spread=ask-bid,mid=(bid+ask)/2,hours_left=(close-end)/3600)

def schedule(unit):
    """Retrospective audit only. Use the start of CBS's air date as a lower bound."""
    if unit.startswith('Survivor Season'):
        first = '2025-09-24' if '49' in unit else '2026-02-25'
        episode = 13 if 'Finale' in unit else int(unit.split()[-1])
        day = pd.Timestamp(first)+pd.Timedelta(weeks=episode-1)
        return day.tz_localize('America/New_York').timestamp()
    if unit.startswith('Love Island USA Season 8'):
        days = [d for d in pd.date_range('2026-06-02','2026-07-12')
                if d!=pd.Timestamp('2026-06-06') and (d.dayofweek!=2 or d==pd.Timestamp('2026-06-03'))]
        n = len(days) if 'Finale' in unit else int(unit.rstrip('?').split()[-1])
        return (days[n-1]+pd.Timedelta(hours=21)).tz_localize('America/New_York').timestamp()
    return np.nan

def quotes(d,pilot=False):
    rows = []
    for r in d[d.sampled | ((not pilot) & d.binary & d.cohort.isin(FOCUS))].itertuples():
        bars = read(RAW/'bars'/(r.ticker+'.json.gz'))['data']['candlesticks']
        for h in (1,6,24):
            rows.append(dict(ticker=r.ticker,h=h,**snapshot(bars,stamp(r.open_time),stamp(r.close_time),h)))
    x = pd.DataFrame(rows).merge(d,on='ticker',validate='many_to_one')
    x['schedule_bound'] = x.broadcast.map(schedule)
    x['pre_schedule'] = x.decision < x.schedule_bound
    for side,ask,y in [('NO',100-x.bid,100*(1-x.yes)),('YES',x.ask,100*x.yes)]:
        for slip in [0,1,3]:
            x[side+str(slip)] = [profit(a,b,slip) for a,b in zip(ask,y)]
    x['gap'] = x.mid-100*x.yes
    p = x.mid/100
    x['brier'] = (p-x.yes)**2
    x['loss'] = -np.log(p.where(x.yes==1,1-p))
    x['week'] = pd.to_datetime(x.decision,unit='s').dt.to_period('W')
    x['month'] = pd.to_datetime(x.decision,unit='s').dt.to_period('M')
    x['band'] = pd.cut(x.mid,[0,20,40,60,80,100],right=False)
    x['width'] = pd.cut(x.spread.round(5),[0,5,10,20,100])
    x['activity'] = pd.cut(x.flow,[-1,0,10,100,np.inf])
    x['remaining'] = pd.cut(x.hours_left,[0,6,24,72,np.inf])
    phrase = x.yes_sub_title.fillna('')
    x['words'] = phrase.str.split('/').str[0].str.split().str.len().clip(upper=3)
    x['alternatives'] = phrase.str.contains('/')
    first = d.groupby(['cohort','yes_sub_title']).open_time.min()
    x['repeat'] = x.set_index(['cohort','yes_sub_title']).index.map(first).to_numpy() < x.open_time.to_numpy()
    names = 'Trump|Fiji|IG / Instagram / TikTok|Feastable|England|Beckham|Ronaldo|Mbappe|MrBeast / Beast|Messi|New York City|Fallon|New York|Haaland|Epstein|Pokemon|Saudi Arabia|Twitch|Shakira|Neymar|Billie Eilish|Gianni / Infantino|Elon / Musk|Taylor / Swift|TikTok|HBO|Netflix|ChatGPT|Greenland|Barcelona|Harry / Kane|Biden|Knicks|Disney|Miami|Bieber'
    generic = 'Drama|Loyal / Loyalty|Million|Alliance|Betray / Betrayed / Betrayal|Water|Bombshell|Hideaway|Dump / Dumped|Ex|Ick|Firepit|Date / Dating|Contestant|Trust|Fire|Target|Puzzle|Key|Money|Challenge|Prize|Subscribe|Time|Billion|Insane|Win|Risk|Reward|Snake|Messy|Record|Threat|Relationship|Shelter|Camera|Elimination|Rope|Pressure|Week|Tour|Fake|Game|House|Ring|Wedding|Quit|Election|Movie'
    x['lexicon'] = np.select([phrase.isin(names.split('|')),phrase.isin(generic.split('|'))],
                             ['Selected names','Selected common terms'],default='Unclassified')
    x.to_csv(OUT/'snapshots.csv',index=False)
    return x[x.eligible].copy()

def sign_test(sums):
    """Count both tails of all weekly sign assignments without a large matrix."""
    def signed(values):
        totals = np.array([0.])
        for v in values:
            totals = np.concatenate((totals+v,totals-v))
        return totals
    cutoff = abs(sums.sum())-1e-8
    if cutoff<=0: return 1.
    left,right = map(signed,np.array_split(sums,2))
    right.sort()
    upper = (len(right)-np.searchsorted(right,cutoff-left)).sum()
    return 2*upper/(len(left)*len(right))

def inference(g,col):
    a = g.dropna(subset=[col]).groupby('broadcast').agg(value=(col,'mean'),week=('week','min'))
    v = a.value.to_numpy()
    w = a.groupby('week').value.agg(['sum','size'])
    n,k = len(v),len(w)
    row = dict(events=n,weeks=k,mean=v.mean() if n else np.nan,
               drop_best=(v.sum()-v.max())/(n-1) if n>1 else np.nan)
    if k<2: return row
    rng = np.random.default_rng(20261228)
    sums = w['sum'].to_numpy()
    ix = rng.integers(k,size=(10000,k))
    boot = sums[ix].sum(1)/w['size'].to_numpy()[ix].sum(1)
    low,high = np.quantile(boot,[.025,.975])
    lo,hi = np.quantile(rng.choice(v,(10000,n)).mean(1),[.025,.975])
    return dict(**row,low=low,high=high,event_low=lo,event_high=hi,
                p=sign_test(sums))

def research(x):
    q = x[x.reason=='Quoted'].copy()
    stats = pd.DataFrame([dict(cohort=c,h=h,test=t,**inference(g,t))
        for (c,h),g in q.groupby(['cohort','h']) for t in ['gap','NO1','YES1']])
    stats['adjusted'] = (stats.p*len(FOCUS)*3*3).clip(upper=1)
    stats.to_csv(OUT/'tests.csv',index=False)
    q = q[q.h==1].copy()
    q['YES price'] = q.mid
    q['YES rate'] = 100*q.yes
    q['NO price'] = 100-q.mid
    q['NO rate'] = 100-100*q.yes
    fields = ['YES price','YES rate','NO price','NO rate','gap','spread','brier','loss','NO0','NO1','NO3','YES1']
    def cut(key):
        by = ['cohort']+([key] if key else [])
        a = q.groupby(by+['broadcast'],observed=True)[fields].mean()
        result = a.groupby(level=by,observed=True).mean()
        result.insert(0,'events',a.groupby(level=by,observed=True).size())
        result.insert(1,'quotes',q.groupby(by,observed=True).size())
        return result
    tables = {k:cut(k) for k in ['', 'band','width','activity','remaining','month','words','alternatives','speaker','repeat','lexicon']}
    for k,t in tables.items(): t.to_csv(OUT/((k or 'summary')+'.csv'))
    return stats,tables




