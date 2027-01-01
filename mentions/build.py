"""Run the notebook cells in order and save identical HTML outputs offline."""
from pathlib import Path
from html import escape
import json, sys, base64
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'scripts'))
from research_layout import REPORT_CSS, notebook_path, report_path, book_id, intro_links, top_bar, href, siblings

from report_charts import CHART_THEME, chart_view

STYLE = REPORT_CSS+"""
svg text {font-family:'Google Sans','Segoe UI',sans-serif}
.section table {white-space:nowrap;font-variant-numeric:tabular-nums}
thead {position:sticky;top:0;background:#f6f8fa}
th,td {text-align:right}
th:first-child {text-align:left}
.figure {overflow-x:auto}
.figure>svg {min-width:570px}
"""
SETUP = """from pathlib import Path
import sys
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'mentions/study.py').is_file())
sys.path.insert(0,str(root/'mentions'))
if (root/'.venv/plot_libs').exists():
    sys.path.append(str(root/'.venv/plot_libs'))
from study import *
from checks import diagnostics
from visuals import *
from IPython.display import HTML, display
def show(html):
    display(HTML(html))
d,e,idx = inventory()
f = d[d.eligible]
"""

def build(name,sections,*,setup=SETUP,custom_topics=None,subtitle=None):
    group = siblings(name)
    other = group[(group.index(name)+1) % len(group)]
    title = sections[0][0]
    path = ROOT.parent / notebook_path(name)
    path.parent.mkdir(parents=True,exist_ok=True)
    kicker = 'Coverage by broadcast and speaker' if name=='M0' else 'Net NO return per contract'
    kicker = subtitle or kicker
    html = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>{STYLE}</style><body><main class="wrap">
{top_bar(name)}
<header class="hero"><div class="hero-kicker">{kicker}</div>"""]
    cells,ns = [],{}
    for i,(heading,paragraph,code) in enumerate(sections):
        level = 2 if i else 1
        if i:
            html.append(('</header>' if i==1 else '</section>')+f'<section class="section" id="s{i}">')
            heading = f'{i:02} · {heading}'
        text = '#'*level+' '+heading+'\n\n'+paragraph
        if not i:
            text += "\n\n" + intro_links(name)
        html.append(f'<h{level}>{escape(heading)}</h{level}><p>{escape(paragraph)}</p>')
        cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
        if not i:
            topics = ({1:'Broadcasts',3:'Eligibility',5:'Quotes',6:'Calendar',7:'Phrases',8:'Timing'}
                      if name=='M0' else {1:'Pricing gap',2:'Calibration',3:'Timing',5:'Execution',7:'Uncertainty',9:'Costs',12:'Stability',14:'Forecasts',15:'Price bands'})
            topics = custom_topics or topics
            html.append('<nav class="chapters" aria-label="Topics">'+''.join(
                f'<a href="#s{j}">{label}</a>' for j,label in topics.items())+'</nav>')
        if not code: continue
        if not i: code = setup+CHART_THEME+code
        outputs = []
        def render(obj):
            if getattr(obj,'format',None)=='png':
                png = base64.b64encode(obj.data).decode('ascii')
                outputs.append(dict(output_type='display_data',metadata={},data={'image/png':png}))
                html.append(chart_view(f'<img alt="{escape(heading)}" src="data:image/png;base64,{png}">', heading))
                return
            content=obj.data
            outputs.append(dict(output_type='display_data',metadata={},data={'text/html':content}))
            html.append(content if content.startswith('<p>') else '<div class="figure">'+content+'</div>')
        with patch('IPython.display.display',render):
            exec(code,ns)
        html.append(f'<details class="code-toggle"><summary>Python source · {i+1}</summary><pre class="code-blk">{escape(code)}</pre></details>')
        cells.append(dict(cell_type='code',source=code.splitlines(True),outputs=outputs,metadata={},execution_count=i+1))
    html.append(f'</section><footer>{book_id(name)} · <a href="{path.name}">Download notebook</a> · <a href="{href(name,report_path(other))}">Open {book_id(other)}</a></footer>')
    nb = dict(nbformat=4,nbformat_minor=4,metadata={'kernelspec':dict(name='python3',language='python',display_name='Python 3')},cells=cells)
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
    path.with_suffix('.html').write_text(''.join(html)+'</main></body></html>',encoding='utf8')

M0 = [
("How many broadcasts can we compare?",
 "The largest comparable group has 27 episodes. A single show can generate dozens of contracts. Count each broadcast once before deciding how much evidence a strategy has.",
 """show(metrics([('Series checked',len(idx)),('All contracts',f'{len(d):,}'),('Eligible phrases',f'{len(f):,}'),('Broadcast groups',f.broadcast.nunique())]))"""),
("How many listings belong to the same show?",
 "The exchange can list two speakers or segments separately. We match episodes by program and date or episode number. The identifiers remain estimates until an independent source confirms them.",
 """units = f.groupby('cohort').agg(listings=('event_ticker','nunique'),broadcasts=('broadcast','nunique'),
    phrases=('ticker','size'),labels=('yes_sub_title','nunique'),first=('open_time','min'),last=('open_time','max')).sort_values('broadcasts',ascending=False)
two_bars(units.broadcasts,units.phrases,'Distinct broadcasts within each group','Contracts from those broadcasts','Broadcasts','Eligible contracts')
overlap=f.groupby('broadcast').cohort.nunique()
show(f'<p>The rows add up to {units.broadcasts.sum()} broadcasts. {sum(overlap>1)} appear in two rows. Survivor splits host and contestant markets. Saturday Night Live can split its monologue and Weekend Update. Counting each episode once leaves {len(overlap)}.</p>')
show(table(units,'Program coverage and opening dates'))
show(table(f[f.broadcast.isin(overlap[overlap>1].index)].groupby(['broadcast','cohort']).size().to_frame('phrases'),'Review overlapping broadcasts'))"""),
("Where did the listings come from?",
 "The December 28, 2026 collection combines the historical and live feeds. The cutoff was November 20. A series can include unrelated broadcasts, so we read the title and speaker rules for each listing.",
 """audit=d.groupby(['feed','status','result']).agg(contracts=('ticker','size'),events=('event_ticker','nunique'),zero_volume=('zero','sum'))
series_counts=idx.nlargest(12,'contracts')[['contracts']].copy()
series_counts['eligible']=f.groupby('series').size().reindex(series_counts.index,fill_value=0)
series_counts.index=series_counts.index.str.removeprefix('KX').str.removesuffix('MENTION')
fig,(ax,)=panels(height=5)
ax.barh(series_counts.index,series_counts.contracts,color='#dde2e8',label='All listings')
ax.barh(series_counts.index,series_counts.eligible,color=BLUE,label='In scope')
ax.invert_yaxis()
ax.set_title('The 12 largest candidate series',loc='left')
ax.set_xlabel('Contracts')
ax.legend(loc='lower right')
finish(fig)
show('<p>The Survivor series includes both the host and contestants. Other series contain no eligible shows. Two event tickers are absent from the event index even though the markets feed contains them.</p>')
show(table(audit,'Settlement, volume and feed coverage'))
show(table(idx,'All 40 series, including empty results'))
show(table(e[~e.indexed],'Unmatched event IDs'))"""),
("Which contracts answer the question?",
 "We ask whether an eligible speaker used a phrase at least once. Count thresholds and contracts that pay when an event fails to qualify answer different questions. We retain zero-volume listings.",
 """flow=pd.Series({'All candidates':len(d),'Selected programs':d.cohort.isin(FOCUS).sum(),
    'Binary outcomes':(d.cohort.isin(FOCUS)&d.binary).sum(),'Single occurrence':len(f)})
fig,(ax,)=panels(height=3)
bars(ax,flow,'Contracts remaining after each screen','Contracts',[GRAY,BLUE,BLUE,GREEN])
finish(fig)
show(f'<p>After the program screen, {flow.iloc[1]-flow.iloc[2]} contracts lacked a binary result. Another {flow.iloc[2]-flow.iloc[3]} failed the occurrence rule. A listed phrase can include alternatives or allow possessive forms.</p>')
show(table(flow.to_frame('contracts'),'Counts after each exclusion'))
show(table(d[~d.occurrence & d.cohort.isin(FOCUS)].groupby(['cohort','yes_sub_title']).size().to_frame('contracts'),'Count thresholds and nonqualifying events'))"""),
("Which shows did the series names miss?",
 "A second search of 134 event titles across eight additional series found five matches. We kept these discoveries outside the initial sample because the pilot results were already visible.",
 """extra=pd.read_csv(OUT/'followup.csv')
found=extra.groupby('event_ticker').agg(contracts=('ticker','size'),example=('title','first'))
fig,(ax,)=panels(height=3)
bars(ax,found.contracts.sort_values(ascending=False),'Additional listings outside the initial sample','Contracts',GRAY)
finish(fig)
show(f'<p>The {len(extra)} additional contracts cover two guest appearances, the Oscars and two technology podcasts. A search by show ticker alone misses appearances listed under a guest’s name.</p>')
show(table(found,'Read the underlying event titles'))"""),
("What does the archive miss?",
 "A listed contract may lack a usable quote. We require both sides of the book at the exact UTC hour boundary at least one, six or 24 hours after opening. We never carry a future quote backward.",
 """x=quotes(d)
coverage=pd.crosstab(x.h,x.reason)
coverage['Feasible NO']=x.groupby('h').NO1.count()
coverage['At price limit']=coverage.Quoted-coverage['Feasible NO']
parts=coverage[['Feasible NO','At price limit','No two-sided quote','No bar','Closed']]
fig,(ax,)=panels(height=3.4)
parts.plot.barh(stacked=True,color=[BLUE,'#91b8fc',RED,GRAY,'#cfd5dc'],ax=ax,width=.65)
ax.set(yticklabels=['1 hour','6 hours','24 hours'],ylabel='',xlabel='Contracts')
ax.invert_yaxis()
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=9)
finish(fig)
show('<p>At one hour, 2,225 contracts had two-sided quotes. Adding 1¢ of slippage put 382 NO prices at or above $1. That leaves 1,843 possible prices. Depth remains unknown. Without the Becker archive we cannot count listings missing from both feeds.</p>')
show(table(coverage,'Reconcile missing bars, unavailable prices and closures'))"""),
("When did the opportunities occur?",
 "An entire run of episodes may fit inside one summer. The grid counts each broadcast in the month when its first eligible contract opened, separately for each group. Dashes mark inactive months.",
 """first=f.groupby(['cohort','broadcast']).open_time.min()
months=pd.to_datetime(first,utc=True,format='mixed').dt.tz_localize(None).dt.to_period('M')
calendar=months.groupby([first.index.get_level_values(0),months]).size().unstack()
calendar=calendar.reindex(columns=pd.period_range(months.min(),months.max(),freq='M'))
calendar.columns=calendar.columns.strftime('%b %y')
heat(calendar,'New broadcast groups by opening month')
show('<p>Love Island and Corden concentrate in summer 2026. MrBeast spans more months. Pooling these programs would mix changes in market conditions with changes in who spoke.</p>')
show(table(calendar,'Monthly broadcast counts'))"""),
("How often do phrases return?",
 "A repeat means the same exact label opened earlier in the same group. This measures the exchange’s listing choices. A phrase that appears in many contracts may still be rare in speech.",
 """repeat=x[x.h==1].groupby('cohort')['repeat'].mean().mul(100).sort_values(ascending=False)
two_bars(repeat,units.labels,'Previously listed phrases','Distinct phrase labels','Share of contracts (%)','Labels')
show('<p>Love Island lists 495 contracts using only 25 distinct labels. The Meyers guest markets use 88 labels across 95 contracts. Those groups offer very different amounts of history for estimating a phrase’s base rate.</p>')
show(table(units[['phrases','labels']].join(repeat.rename('repeat_pct')),'Phrase coverage by program'))"""),
("How much time is visible before release?",
 "For Survivor we use midnight in New York at the start of the CBS air date. For Love Island we use the scheduled 9 p.m. Eastern release. We lack equivalent checks for the other nine groups.",
 """known=x[x.schedule_bound.notna() & x.mid.notna()].copy()
known['lead']=(known.schedule_bound-known.decision)/3600
fig,axes=panels(2,3.4)
for ax,c in zip(axes,FOCAL):
    g=known[known.cohort==c]
    ax.boxplot([g.loc[g.h==h,'lead'] for h in [1,6,24]],tick_labels=['1 h','6 h','24 h'],showfliers=False,
               medianprops={'color':BLUE,'linewidth':2})
    ax.axhline(0,color=RED,ls='--',lw=1)
    ax.set_title(c,loc='left')
    ax.set(xlabel='Time after listing',ylabel='Hours before schedule cutoff')
finish(fig)
show('<p>All observed six-hour quotes in these three groups preceded the cutoff. A scheduled release still cannot exclude early distribution or leaks. The boxes show the middle half of quote times and omit outlier points.</p>')
show(table(known.groupby(['cohort','h']).pre_schedule.agg(['size','sum']),'All quotes and quotes before the schedule cutoff'))"""),
("What should we test next?",
 "Keep each program and speaker scope separate. Use EM-02 to compare the pricing gap with the amount a NO buyer could retain after costs. Confirm episode identities, release times and available size before using the results for a trading rule.",None)]

if __name__=='__main__':
    build('M0',M0)
