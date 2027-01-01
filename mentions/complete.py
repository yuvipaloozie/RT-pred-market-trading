"""Extend the deterministic pilot to the full set of selected binary markets."""
from collect import bars, markets, run, sample
from study import classify, FOCUS

if __name__=='__main__':
    ms = markets()
    pilot = {m['ticker'] for m in sample(ms)}
    run(bars,[m for m in ms.values() if m['ticker'] not in pilot and
              m['result'] in ('yes','no') and classify(m)[0] in FOCUS])

