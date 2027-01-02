"""Independent retrospective scoring clocks. Never use these to create trading times."""
from mentions_pit.collect import *
from optimism.acquire import sources
from urllib.request import urlopen
from urllib.error import HTTPError
import re
D=RAW/'games'
D.mkdir(exist_ok=True)
L={'NBA':'basketball/nba','WNBA':'basketball/wnba','NCAAB':'basketball/mens-college-basketball','NCAA':'football/college-football','NFL':'football/nfl','NHL':'hockey/nhl','WC':'soccer/fifa.world','MLB':'mlb'}
ALIASES={'GS':['GSW'],'NY':['NYK'],'WSH':['WAS'],'SA':['SAS'],'UTAH':['UTA'],'NO':['NOP'],'PHX':['PHO'],'BKN':['BRK'],'CHA':['CHO'],'NJ':['NJD'],'LA':['LAK','LAS'],'TB':['TBL','TBR'],'SJ':['SJS'],'VGK':['VEG'],'SF':['SFG'],'SD':['SDP'],'KC':['KCR'],'AZ':['ARI'],'ATH':['OAK'],'WSN':['WSH'],'CWS':['CHW'],'JAX':['JAC'],'GB':['GNB'],'NE':['NWE'],'LV':['LVR'],'BAL':['BALT'],'USA':['US'],'GER':['DEU'],'CIV':['COT']}
last=0
def get(name,url):
    global last
    f=D/(name+'.json.gz')
    if f.exists():return q.c.read(f)['data']
    if 'offline' in sys.argv:return {}
    for i in range(4):
        try:
            time.sleep(max(0,last+.55-time.monotonic()))
            last=time.monotonic()
            with urlopen(url,timeout=20) as a:data=json.load(a)
            ob=dict(url=url,at=datetime.now(timezone.utc).isoformat(),data=data)
            with gzip.open(f.with_suffix('.tmp'),'wt',encoding='utf8') as w:json.dump(ob,w)
            f.with_suffix('.tmp').replace(f)
            return data
        except Exception as err:
            if i==3 or isinstance(err,HTTPError) and err.code in [400,404]:
                print(name,err,flush=True);return {}
            time.sleep(2**(i+1))
def schedule(league,date):
    if league=='MLB':
        url='https://statsapi.mlb.com/api/v1/schedule?sportId=1&date='+date+'&hydrate=team'
        data=get(league+date,url)
        for d in data.get('dates',[]):
            for g in d['games']:
                ts=[g['teams'][k]['team'] for k in ['away','home']]
                yield str(g['gamePk']),g['gameDate'],[(t.get('abbreviation',''),[t.get(k,'') for k in ['name','locationName','teamName']]) for t in ts]
    else:
        url='https://site.api.espn.com/apis/site/v2/sports/'+L[league]+'/scoreboard?dates='+date.replace('-','')+'&limit=500'+('&groups=50' if league=='NCAAB' else '')
        data=get(league+date,url)
        for g in data.get('events',[]):
            ts=[r['team'] for r in g['competitions'][0]['competitors']]
            if len(ts)!=2:continue
            yield g['id'],g['date'],[(t.get('abbreviation',''),[t.get(k,'') for k in ['displayName','shortDisplayName','location','name']]) for t in ts]
def match(suffix,title,ts):
    a,b=ts
    codes=lambda x:[x]+ALIASES.get(x,[]) if x else []
    if any(suffix in [x+y,y+x] for x in codes(a[0]) for y in codes(b[0])):return 'both codes'
    words=lambda names:{w.lower() for w in names if w and len(w)>2 and re.search(r'(?<!\w)'+re.escape(w)+r'(?!\w)',title,re.I)}
    p,r=words(a[1]),words(b[1])
    if p-r and r-p:return 'both names'
    return ''
def first(league,gid):
    if league=='MLB':
        url='https://statsapi.mlb.com/api/v1.1/game/'+gid+'/feed/live?fields=liveData,plays,allPlays,playEvents,startTime,isPitch,index'
        d=get(league+gid,url)
        plays=d.get('liveData',{}).get('plays',{}).get('allPlays',[])
        e=next((a for r in plays for a in r.get('playEvents',[]) if a.get('isPitch')), {})
        return e.get('startTime'),'First pitch',url
    url='https://site.api.espn.com/apis/site/v2/sports/'+L[league]+'/summary?event='+gid
    data=get(league+gid,url)
    drives=(data.get('drives') or {}).get('previous') or [{}]
    opening={'NBA':'12:00','WNBA':'10:00','NHL':'0:00','WC':'','NCAAB':'20:00','NFL':'15:00','NCAA':'15:00'}
    for p in (data.get('plays') or data.get('keyEvents') or drives[0].get('plays') or [])[:8]:
        if league in opening and p.get('clock',{}).get('displayValue')!=opening[league]:continue
        if p.get('period',{}).get('number')!=1:continue
        name=(p.get('type') or {}).get('text','') or ''
        if re.search('jump ?ball|kickoff|kick.off|faceoff|start of (game|1st|first)|period start',name,re.I):
            return p.get('wallclock'),name,url
    return None,'No start play',url
def events():
    for k in [*L,'SNF','TNF']:
        s='KX'+k+'MENTION'
        titles={m['event_ticker']:m['title'] for folder in ['archive','live'] for f in (sources(s)/folder).glob(s+'_*.gz') for m in q.c.read(f)['data']['markets']}
        for e,title in sorted(titles.items()):
            m=re.fullmatch(r'(\d{2}[A-Z]{3}\d{2})(.*)',e.split('-',1)[1])
            if not m:continue
            try:date=datetime.strptime(m[1],'%y%b%d').date().isoformat()
            except ValueError:continue
            yield e,title,('NFL' if k in ['SNF','TNF'] else k),date,m[2]
def collect():
    rows=[]
    for i,(e,title,league,date,suffix) in enumerate(events()):
        try:
            g=[(match(suffix,title,t),gid,start,t) for gid,start,t in schedule(league,date)]
            candidates=[r for r in g if r[0]=='both codes'] or [r for r in g if r[0]=='both names']
            if len(candidates)!=1:continue
            how,gid,start,t=candidates[0]
            at,name,url=first(league,gid)
            stamp=pd.to_datetime(at,utc=True,errors='coerce')
            scheduled=pd.to_datetime(start,utc=True)
            if pd.notna(stamp) and abs(stamp-scheduled)>pd.Timedelta(hours=4):stamp=pd.NaT
            rows.append(dict(event=e,league=league,game=gid,method=how,teams=' / '.join(x[0] for x in t),title=title,
                 game_scheduled=scheduled,play=stamp,kind=name,url=url))
        except Exception as ex:print('failed',e,ex,flush=True)
        if i%20==0:print(i,e,len(rows),flush=True)
    a=pd.DataFrame(rows)
    a.to_csv(P/'sports.csv',index=False)
    print(a.groupby('league').play.agg(['size','count']),flush=True)
if __name__=='__main__':collect()
