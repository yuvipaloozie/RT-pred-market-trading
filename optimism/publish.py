"""Rebuild and audit a locked snapshot after a collector milestone."""
from optimism.panel import *
import subprocess,os
def refresh():
    env=dict(os.environ,MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    for args in [['-m','optimism.panel'],['-m','optimism.check'],['-m','optimism.books'],['-m','optimism.check','html'],['scripts/check_notebooks.py']]:
        print(datetime.now(timezone.utc),args,flush=True)
        subprocess.run([sys.executable,*args],env=env,cwd=ROOT.parent,check=True)
def counts(con,legacy,frame):
    got=legacy|{r[0] for r in con.execute('select ticker from bars')}
    todo=frame[~frame.ticker.isin(got)]
    return len(todo),int(todo.slot.eq(1).sum())
if __name__=='__main__':
    if 'finish' in sys.argv:
        # Run this only after the original collector stops.
        from optimism.repair import repair
        u=pd.read_csv(P/'inventory.csv.gz')
        con=db()
        n,m=counts(con,set(cache()),u[u.speech])
        con.close()
        if n>1500:collect()
        repair()
    refresh()
