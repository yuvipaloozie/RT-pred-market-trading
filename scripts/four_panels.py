"""Notebook 6 diagnostics on the historical paper candidates."""


def add_four(book, add_analysis):
    import base64
    from pathlib import Path
    env = {}
    add_analysis(book, "How much does the fill price matter?",
        """We start each account again at $10,000. The first chart charges more for each NO contract. The second changes one rule at a time. A tighter spread means the buyer and seller agree more closely on price. The depth test limits each order to 100 contracts.

The earlier stress tests in Notebook 3 used different trades. Here all four rules see the same 118 films. Price and T21 can only use contracts with saved forecasts. We keep the models fixed throughout.""",
        """
from pathlib import Path
import json, hashlib
import matplotlib.pyplot as plt
import pandas as pd
stress, shuffle = [json.loads(Path('data/four_'+s+'.json').read_text()) for s in ('stress','shuffle')]
for report in (stress, shuffle):
    for path, checksum in report['hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==checksum, path
cases = stress['scenarios']
keys = ['A2','Price','S3-NO','T21']
palette = ['#00a86b','#2979ed','#697586','#e94b49']
def net(name, key):
    return cases['all/'+name][key]['net_pnl']
fig, (left,right) = plt.subplots(1,2,figsize=(11,3.6), layout='constrained')
tests = ['depth_100','spread_2c','window_10_5','window_14_7']
for j,(key,color) in enumerate(zip(keys,palette)):
    cents=[0,1,2,3,5]
    left.plot(cents,[net('slip_'+str(i)+'c' if i else 'base',key) for i in cents], 'o-',label=key,color=color)
    right.scatter([net(s,key) for s in tests],[i+(j-1.5)*.16 for i in range(4)],color=color)
left.set(xlabel='Extra cents paid per contract',ylabel='Net profit ($)',xticks=cents,ylim=(0,None))
left.legend(ncol=2,frameon=False)
right.set(yticks=range(4),yticklabels=['100 contracts','2¢ spread','T−10 to T−5','T−14 to T−7'],xlabel='Net profit ($)',xlim=(0,None))
for case in ('base','depth_100_slip_5c','edge_1c','edge_5c'):
    print(case, {k:v['net_pnl'] for k,v in cases['all/'+case].items()})
""",env)
    image = book.cells[-1].outputs[-1].data["image/png"]
    Path("assets/four_stress.png").write_bytes(base64.b64decode(image))
    add_analysis(book, "What survives a shuffle?",
        """First we replace the selected strikes with random eligible ones, keeping the dates and budgets. Then we shuffle whole film scores within the same year and similar market forecasts. Both strikes on a film share the same outcome score. Training stays fixed, so these checks cannot tell us how a newly trained model would perform on unseen films.

We also remove each account’s five biggest winners and resize its remaining trades. The last column shows how far the balance fell from its peak in a bad simulation. Only 5% of the simulated paths had a deeper weekly decline. Open positions can lose value between settlements.""",
        """
print('Net dollars from actual trades and two separate random experiments')
print('Rule       Actual    Random strike mean    Shuffled median    Drop top 5    Drawdown')
for row in shuffle['results']:
    k = row['strategy']
    print(f"{k:6} {row['net_pnl']:10,.0f} {stress['placebos'][k]['random_mean']:20,.0f} {row['shuffle']['median']:18,.0f} {row['drop5']:13,.0f} {row['dd95_pct']:10.1f}%")
print('Random strike draws',stress['draws'],' / score shuffles',shuffle['draws'],' / drawdown paths',shuffle['risk_draws'])
""",env)
    add_analysis(book, "Does a challenger beat A2?",
        """A skipped film contributes zero. The first comparison counts every opportunity. The second restarts each portfolio on only the films all four chose. We only know that subset in hindsight, so we cannot use it as an entry rule.

We sample four-week blocks together to keep nearby releases and all strikes on one movie together. Intervals show plausible differences in dollars per film. The adjusted p-value accounts for six comparisons within each group. None cleared 5% on the full sample. The dashboard now follows A2 as the primary paper account alongside three challengers. Future settlements will give us fresh evidence.""",
        """
for sample in ('all/base','matched/base'):
    print(sample,'   Difference vs A2 per film     95% interval     Adjusted p')
    for x in stress['paired'][sample]:
        if x['control']=='A2':
            lo,hi=x['ci']
            print(f"{x['strategy']:6} {x['films']:3} films  {x['mean']:8.2f}          [{lo:6.2f}, {hi:6.2f}]     {x['p_holm']:.3f}")
""",env)
