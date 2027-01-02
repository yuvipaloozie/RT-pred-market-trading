"""Frozen original announced times. Only ticker-date and both team codes can join."""
import re, pdfplumber,hashlib
from mentions_pit.collect import *
NBA_URL='https://cdn.nba.com/manage/2025/08/2025-26-NBA-Regular-Season-National-Games-Schedule-8-14-25.pdf'
NFL_URL='https://media.nfl.com/content/dam/communications/football-communications/2025/news/.05%2014%2025%20-%202025%20NFL%20Schedule%20-%20By%20Week.pdf'
NBA=dict(zip('Atlanta|Boston|Brooklyn|Charlotte|Chicago|Cleveland|Dallas|Denver|Detroit|Golden State|Houston|Indiana|L.A. Clippers|L.A. Lakers|Memphis|Miami|Milwaukee|Minnesota|New Orleans|New York|Oklahoma City|Orlando|Philadelphia|Phoenix|Portland|Sacramento|San Antonio|Toronto|Utah|Washington'.split('|'),'ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS'.split()))
NFL=dict(zip('Cardinals Falcons Ravens Bills Panthers Bears Bengals Browns Cowboys Broncos Lions Packers Texans Colts Jaguars Chiefs Raiders Chargers Rams Dolphins Vikings Patriots Saints Giants Jets Eagles Steelers 49ers Seahawks Buccaneers Titans Commanders'.split(),'ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LV LAC LA MIA MIN NE NO NYG NYJ PHI PIT SF SEA TB TEN WAS'.split()))
def archive(u):
    target=set(u.event)
    records=[]
    for league,filename,day,url in [('NBA','nba_national.pdf','2025-08-16',NBA_URL),('NFL','nfl.pdf','2025-05-17',NFL_URL)]:
        f=RAW/filename
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        with pdfplumber.open(f) as doc:
            for n,page in enumerate(doc.pages,1):
                date=None
                for line in page.extract_text().splitlines():
                    if league=='NBA':
                        m=re.search(r'(\d+/\d+/\d+) (.+?) at (.+?) \d+:\d+ [AP]M (\d+:\d+ [AP]M)',line)
                        if not m:continue
                        date=datetime.strptime(m[1],'%m/%d/%y')
                        a,b=NBA.get(m[2]),NBA.get(m[3])
                        clock=m[4]
                    else:
                        m=re.search(r'\w+day, (\w+ \d+, 202[56])',line)
                        if m:date=datetime.strptime(m[1],'%B %d, %Y')
                        if not date:continue
                        m=re.search(r'(\w+) (?:at|vs) .+? (\w+) (?:\(.*?\) )?\d+:\d+[ap] \(\w+\) (\d+:\d+[ap])',line)
                        if not m:continue
                        a,b=NFL.get(m[1]),NFL.get(m[2])
                        clock=m[3][:-1]+' '+m[3][-1].upper()+'M'
                    if not a or not b:continue
                    start=pd.Timestamp(datetime.strptime(date.strftime('%Y-%m-%d')+' '+clock,'%Y-%m-%d %I:%M %p'),tz='America/New_York').tz_convert('UTC')
                    key='KX'+league+'MENTION-'+date.strftime('%y%b%d').upper()+a+b
                    if key in target:
                        records.append(dict(event=key,scheduled=start,updated=pd.Timestamp(day,tz='UTC'),milestone='release-'+key,primary=True,approx=False,
                                    title=a+' at '+b,kind='original_schedule',source=url+'#page='+str(n),captured=pd.Timestamp(f.stat().st_mtime,unit='s',tz='UTC'),digest=digest))
    d=pd.DataFrame(records)
    assert d.event.is_unique
    d.to_csv(P/'releases.csv',index=False)
    return d
if __name__=='__main__':print(archive(base()).event.str.split('-').str[0].value_counts())
