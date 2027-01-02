"""Recover gaps on the other side of Kalshi's moving archive boundary."""
from optimism.quotes import *
from collections import Counter
def repair(logged=False):
    con=db()
    done=set(cache())|{t for t, in con.execute('select ticker from bars')}
    todo=queue(done)
    if logged:
        errors={line.split(' ')[0] for line in (ROOT/'census.log').read_text().splitlines() if '404,' in line}
        todo=[r for r in todo if r[0] in errors]
    print('Checking',len(todo),'missing files',flush=True)
    missing=[]
    for t,s,feed,e,start in todo:
        other='live' if feed=='archive' else 'archive'
        key,body=fetch((t,s,other,e,start))
        if not body and not logged:key,body=fetch((t,s,feed,e,start))
        if body:
            with con:con.execute('insert or ignore into bars values(?,?)',(key,body))
        else:missing.append(t)
    print('Still missing',len(missing),flush=True)
    if not logged:(ROOT/'missing.log').write_text('\n'.join(missing))
if __name__=='__main__':repair('logged' in sys.argv)
