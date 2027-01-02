"""Separate surviving schedules, time-qualified versions, and independent ex-post evidence."""
from mentions_pit.collect import *
from collections import defaultdict
import re
H=[168,96,72,48,24,12,6,3,2,1]
def parse():
    u=base()
    members=set(u.event)
    rows=[]
    groups=defaultdict(set)
    streams=[RAW/'schedule',ROOT.parent/'combined/raw/timing',ROOT.parent/'earnings_nl/raw/timing']
    for folder in streams:
        for f in sorted(folder.glob('*.json.gz')):
            ob=q.c.read(f)
            for m in ob['data'].get('milestones',[]) or []:
                primary=set(m.get('primary_event_tickers') or [])
                related=set(m.get('related_event_tickers') or [])
                events=(related|primary)&members
                if not events:continue
                msg=' '.join(str(m.get(k) or '') for k in ['title','notification_message'])
                approx=bool(re.search(r'\b(tbd|estimated|tentative|tba|unconfirmed|time unknown|subject to change)\b',msg,re.I))
                if len(events)>1:groups[m['id']].update(events)
                for event in events:
                    rows.append(dict(event=event,scheduled=m['start_date'],updated=m.get('last_updated_ts'),milestone=m['id'],
                       primary=event in primary,kind=m['type'],approx=approx,title=m['title'],captured=ob['at'],source=f.relative_to(ROOT.parent).as_posix()))
    r=pd.DataFrame(rows)
    for col in ['scheduled','updated','captured']:r[col]=pd.to_datetime(r[col],format='mixed',utc=True)
    r=r.sort_values('captured').drop_duplicates(['event','scheduled','updated','milestone','primary','approx'])
    # Conservative audit of shared broadcasts. Never use these IDs as model inputs.
    parent={e:e for e in members}
    def find(e):
        while e!=parent[e]:
            parent[e]=parent[parent[e]]
            e=parent[e]
        return e
    def join(events):
        keys=sorted(set(find(e) for e in events))
        for e in keys[1:]:parent[e]=keys[0]
    for a in groups.values():join(a)
    # Merge known split broadcasts where event titles/segments share one episode.
    shows=pd.read_csv(ROOT.parent/'mentions/processed/contracts.csv',keep_default_na=False)
    for label,g in shows.groupby('broadcast'):
        if label:join(set(g.event_ticker)&members)
    z=u.groupby('event').agg(series=('series','first'),domain=('domain','first'),opened=('opened','min'),contracts=('ticker','size')).reset_index()
    z['cluster']=z.event.map(find)
    z['cohort']=z.groupby('cluster').opened.transform('min')
    # Prioritize direct event links for the descriptive ledger. Secondary associations stay audit-only.
    a=r.sort_values(['primary','captured','updated'],na_position='first').drop_duplicates('event',keep='last')
    z=z.merge(a,on='event',how='left',validate='1:1')
    from mentions_pit.release import archive
    published=archive(u)
    z=z.merge(published[['event','scheduled','updated','source']].rename(columns={'scheduled':'announced_start','updated':'announcement_gate','source':'announcement'}),on='event',how='left',validate='1:1')
    # Contemporary notices, with next-day Eastern gates for date-only releases.
    # These are manually transcribed from the linked notices, never first-play timestamps.
    week14='https://media.nfl.com/news-and-releases/week-14-scheduling-update--dec--7-bears-packers-game-now-4-25-p-'
    revisions=[
      ('KXNFLMENTION-25DEC07CINBUF','2025-11-21 05:00','2025-12-07 18:00',week14),
      ('KXNFLMENTION-25DEC07CHIGB','2025-11-21 05:00','2025-12-07 21:25',week14),
      ('KXNFLMENTION-25DEC21NEBAL','2025-12-09 05:00','2025-12-22 01:20','https://media.nfl.com/news-and-releases/week-16-flex-scheduling--patriots-ravens-to-sunday-night'),
      ('KXNBAMENTION-26JAN31SASCHA','2026-01-31 05:00','2026-01-31 17:00','https://www.nba.com/news/spurs-hornets-jan-31-rescheduled'),
      ('KXNBAMENTION-26FEB02MINMEM','2026-02-02 15:00','2026-02-03 00:30','https://www.nba.com/timberwolves/news/how-to-watch-timberwolves-grizzlies-tonight-game-preview-injury-updates-and-tv-and-streaming-info')]
    fixes=pd.DataFrame([dict(event=k,scheduled=pd.Timestamp(d,tz='UTC'),updated=pd.Timestamp(g,tz='UTC'),
        source=url,captured=pd.Timestamp('2027-01-02 07:23',tz='UTC'),primary=True,approx=False,
        milestone='release-'+k,kind='schedule_revision',title='Revised game schedule') for k,g,d,url in revisions])
    assert fixes.event.isin(published.event).all()
    r=pd.concat([r,published,fixes],ignore_index=True)
    z['versions']=z.event.map(r.groupby('event').scheduled.nunique()).fillna(0).astype(int)
    z['eligibility']=np.select([z.scheduled.isna(),~z.primary.eq(True),z.approx.eq(True),z.updated.isna(),z.updated>=z.scheduled,z.scheduled>=END,z.opened>=z.scheduled],
        ['No link','Related only','Tentative','Undated','Updated after start','Future','Already started'],'Dated primary')
    # Keep even the most recent event ticker and actual game clock strictly outside signal features.
    if (P/'sports.csv').exists():
        audit=pd.read_csv(P/'sports.csv')
        z=z.merge(audit[['event','game_scheduled','play','kind','method','url']].rename(columns={'kind':'first_play_type'}),on='event',how='left',validate='1:1')
    z.to_csv(P/'events.csv',index=False)
    r.to_csv(P/'versions.csv',index=False)
    return z,r
def qualified(z,r):
    rows=[]
    primary=r[r.primary&r.updated.notna()&r.scheduled.notna()&(r.updated<=r.captured)]
    # Each potential firing is evaluated using the versions known then.
    for key,a in primary.groupby('event'):
        records=list(a.sort_values('updated').itertuples())
        for h in H:
            for item in sorted(records,key=lambda x:x.scheduled):
                when=item.scheduled-pd.Timedelta(hours=h)
                if when>=END or item.updated>=when or item.approx:continue
                past=[j for j in records if j.updated<when]
                latest=max(j.updated for j in past)
                now=[j for j in past if j.updated==latest]
                if item.updated!=latest or len(set(j.scheduled for j in now))!=1 or any(j.approx for j in now):continue
                exchange=[j for j in past if j.kind not in ('original_schedule','schedule_revision')]
                if len(set(j.milestone for j in exchange))>1 and len(set(j.scheduled for j in exchange))>1:continue
                rows.append(dict(event=key,h=h,decision=when,scheduled=item.scheduled,updated=item.updated,source=item.source,milestone=item.milestone))
                break
    out=pd.DataFrame(rows).merge(z[['event','opened','domain','cluster','cohort']],on='event',validate='m:1')
    out=out[out.opened<out.decision].copy()
    assert (out.updated<out.decision).all() and not out.duplicated(['event','h']).any()
    out.to_csv(P/'triggers.csv',index=False)
    return out
if __name__=='__main__':
    z,r=parse()
    t=qualified(z,r)
    print(pd.crosstab(z.domain,z.eligibility).to_string())
    print('total',len(z),'cluster',z.cluster.nunique(),'link',z.scheduled.count(),'dated',t.event.nunique())
    print(pd.crosstab(t.cohort.dt.strftime('%Y-%m'),t.h).to_string())
