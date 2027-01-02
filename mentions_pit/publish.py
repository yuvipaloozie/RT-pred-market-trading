"""Build the standalone HTML and executable reports, preserving frozen RT assets."""
from pathlib import Path
import json,re,sys,subprocess
ROOT=Path(__file__).resolve().parent
def run(*args):
    print('Running',args,flush=True)
    subprocess.run([sys.executable,*args],cwd=ROOT.parent,check=True)
def additions(s):
    return s.replace('}\nTRACKS =',(ROOT/'layout.txt').read_text(encoding='utf8').rstrip()+'\n}\nTRACKS =')
def catalog():
    layout=ROOT.parent/'scripts/research_layout.py'
    s=layout.read_text(encoding='utf8')
    if '"MP1"' not in s:layout.write_text(additions(s),encoding='utf8')
    from scripts.research_layout import siblings,report_path,notebook_path,BOOKS,top_bar,intro_links,book_id
    p=ROOT.parent/notebook_path('OT6')
    b=json.loads(p.read_bytes())
    b['cells'][0]['source'][-1]=intro_links('OT6')
    p.write_text(json.dumps(b,ensure_ascii=False,indent=1),encoding='utf8')
    for k in siblings('OT6'):
        if k.startswith('MP'):continue
        p=ROOT.parent/report_path(k)
        s=p.read_text(encoding='utf8')
        s,n=re.subn('<div class="top-bar">.*?</nav></div>',lambda _:top_bar(k),s,count=1,flags=re.S)
        assert n==1
        p.write_text(s,encoding='utf8')
    rows=[];cards=[]
    for i,txt in enumerate(['Audit full-lifecycle hourly prices and gaps.','Check schedule evidence, revisions and independent clocks.','Review split membership and evaluate probability forecasts.'],1):
        k='MP'+str(i)
        label=BOOKS[k][2]
        a=notebook_path(k).relative_to('notebooks').as_posix()
        h=report_path(k).relative_to('notebooks').as_posix()
        rows.append(f'| {book_id(k)} | [{label}]({a}) | [HTML]({h}) | {txt} |')
        cards.append(f'<article><span>{book_id(k)}</span><div><a href="notebooks/{h}">{label}</a><p>{txt}</p></div></article>')
    p=ROOT.parent/'notebooks/README.md'
    s=p.read_text(encoding='utf8')
    if 'mp_01_lifecycle_prices' not in s:
        i=s.index('RT phases 4')
        p.write_text(s[:i]+'### 05 · Point-in-time data and model evaluation\n\n[Research design](../mentions_pit/DESIGN.md) · [Rebuild instructions](../mentions_pit/README.md)\n\n| ID | Notebook | Report | Focus |\n|---|---|---|---|\n'+'\n'.join(rows)+'\n\n'+s[i:],encoding='utf8')
    p=ROOT.parent/'research_guide.html'
    s=p.read_text(encoding='utf8')
    if 'mp_01_lifecycle_prices' not in s:
        i=s.index('</article>',s.index('ot_06_validation.html'))+10
        p.write_text(s[:i]+'\n<h3>05 · Point-in-time data and model evaluation</h3>\n'+'\n'.join(cards)+s[i:],encoding='utf8')
    p=ROOT.parent/'notebooks/STYLE_GUIDE.md'
    s=p.read_text(encoding='utf8')
    if '05 for MP' not in s:p.write_text(s.replace('and 04 for OT within Mentions',', 04 for OT and 05 for MP within Mentions').replace('for NL ,','for NL,'),encoding='utf8')
if __name__=='__main__':
    if 'reports' not in sys.argv:
        for module in ['schedule','archive','panel','bench','check']:
            run('-m','mentions_pit.'+module)
    catalog()
    run('-m','mentions_pit.books')
    run('-m','mentions_pit.check','html')
    run('scripts/check_notebooks.py')
