"""Independent check for omissions. Never feed this follow-up scan to the initial tests."""
from collect import get, ROOT
import re, csv

extra = ['KX'+s+'MENTION' for s in ('','PERSON','KAMALA','PAUL','SHIRLEY','PORTNOY','KING','LEBRON')]
pattern = re.compile(r'Colbert|SNL\b|Saturday Night Live|Kimmel|After Hours|Corden|Survivor|MrBeast|Love Island|Fallon|Meyers|Tonight Show|Late Show|Late Night|award|Oscar|Grammy|podcast|reality|YouTube|Netflix|celebrity',re.I)

def scan():
    summary = []
    for s in extra:
        page,params,seen = 0,dict(series_ticker=s,limit=200),set()
        while True:
            data = get(f'followup/{s}_{page}','events',**params)
            for e in data['events']:
                title = e['title']
                summary.append([s,e['event_ticker'],title,int(bool(pattern.search(title)))])
            cur = data.get('cursor')
            if not cur: break
            assert cur not in seen
            seen.add(cur)
            params['cursor'] = cur
            page += 1
    with (ROOT/'processed/discovery.csv').open('w',encoding='utf8',newline='') as f:
        w = csv.writer(f)
        w.writerow(['series','event','title','review'])
        w.writerows(summary)
    shortlisted = {event for _,event,_,flag in summary if flag}
    rows = {}
    for s in sorted({name for name,_,_,flag in summary if flag}):
        for path in ('markets','historical/markets'):
            params = dict(series_ticker=s,limit=1000)
            seen = set()
            while True:
                data = get(f'followup/{path}/{s}_{len(seen)}',path,**params)
                for m in data['markets']:
                    if m['event_ticker'] in shortlisted:
                        rows[m['ticker']] = [m.get(k) for k in fields]
                cursor = data.get('cursor')
                if not cursor: break
                assert cursor not in seen
                seen.add(cursor)
                params['cursor'] = cursor
    with (ROOT/'processed/followup.csv').open('w',encoding='utf8',newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows.values())

fields = ['event_ticker','ticker','title','yes_sub_title','open_time','close_time','result','volume_fp']
if __name__=='__main__': scan()
