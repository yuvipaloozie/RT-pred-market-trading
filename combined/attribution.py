"""Additional MN chapters comparing historical EDA with a held-constant reprice."""
AUDIT_ADD=[
('Why did the first screen find a 25¢ NO return?',
 'EDA-02 ranked recent contracts by feed and final close, then kept at most five per call with final volume of at least 300. A phrase can affect when the exchange closes its contract. At entry nobody knows that ordering. Rebuild the filter within the very same 21 calls.',
 """from combined.bridge import inventory as old_inventory, selection, economics as costs
old=old_inventory()
pick,draws=selection(old)
stages=100*pick[['all_terms','volume','latest_five','chosen','priced']].mean()
stages.index=['All phrases','Final volume ≥ 300','Latest five, averaging ties','Five actually picked','With original quotes']
fig,(ax,)=panels(height=3.5)
bars(ax,stages,'The closing-time ranking changes which side wins','YES frequency (%) · equal weight per call',fmt='%.2f')
finish(fig)
orig=costs(old[old.priced])
note(f'The original midpoint was {orig.mid:.2f}¢ against a {orig.actual:.2f}% YES frequency. The {orig.gap:.2f}¢ gap paid {orig.half:.2f}¢ in half spread, {orig.fee:.2f}¢ in fees and 1¢ in slippage, leaving {orig.net:.2f}¢. The volume screen alone barely changes the YES rate. Ranking by final close lowers it by {stages.iloc[1]-stages.iloc[2]:.2f} points.')
note('The original file has 110 phrases on 22 calls. One call opened too late for the 72-hour test. Four other rows lack a usable quote. Within each retained call, the five picks match the latest closes allowing for ties. The comparison uses settlement labels alone to isolate selection. MN-04 reprices the alternatives.')
detail(pick,'YES fractions at each stage and closing-time range in seconds')
detail(old[old.priced].groupby('event').agg(contracts=('ticker','size'),midpoint=('mid','mean'),YES=('y','mean'),NO_net=('net','mean')),'Reconstruct the original 101 prices')
note('<a href="../01_combined_research/mn_04_trading_tests.html#s11">See the same-call profit comparison in MN-04</a>')"""),
('Would ordinary sampling produce this many NO outcomes?',
 'Randomly choose five of the volume-qualified contracts per call without replacement, holding each call’s actual mix of winners fixed. Repeat 50,000 times using seed 561. This diagnoses selection. It does not test a tradable rule.',
 """fig,(ax,)=panels(height=3.5)
ax.hist(draws,bins=32,color=BLUE,alpha=.85,label='Random five per call')
ax.axvline(stages.iloc[3],color=RED,lw=2,label='Actual five per call')
ax.set_title('YES frequency under random selection within calls',loc='left')
ax.set(xlabel='YES frequency (%)',ylabel='Simulations')
ax.legend(loc='upper left')
finish(fig)
low,high=np.quantile(draws,[.025,.975])
note(f'The central 95% of draws span {low:.1f}% to {high:.1f}%. Of 50,000 draws, {int((draws<=stages.iloc[3]+1e-8).sum())} were as low as the actual picks. The median span between first and last close among qualifying contracts was just {pick.close_span_s.median():.0f} seconds. Seconds of final processing order were enough to change inclusion.')
note('The original weekly interval measures variability within an already biased selection. Resampling weeks cannot repair that. The new quote panel samples tickers by hash before inspecting outcomes or volume. This removes the closing-time ranking, while retaining the limitations of a retrospective catalog.')""")]

TRADE_ADD=[
('Where did the original 25.19¢ go?',
 'Start with EDA-02’s actual prices, then retrieve fresh candles for every sibling. Use the same calls, the last quote at most 24 hours old at 72 hours before final close, the same 1¢ slippage and the same rounded fee. The only change between the second and third rows is removal of the final-close ranking and five-contract cap.',
 """from combined.bridge import inventory as old_inventory,matched,paired_stats
old=old_inventory()
bridge,per_call=matched(old,x)
ci=paired_stats(old,per_call)
top=bridge.iloc[:4]
fig,(ax,)=panels(height=3.6)
bars(ax,top.net,'NO profit on the original calls · same pricing convention','Net cents per contract, equal call weights',fmt='%+.2f')
finish(fig)
first,again,volume,all_terms=[row for _,row in top.iterrows()]
note(f'Original {first.net:+.2f}¢. Refreshing those five picks per call gives {again.net:+.2f}¢. Including the other volume-qualified phrases gives {volume.net:+.2f}¢. Removing the volume threshold gives {all_terms.net:+.2f}¢. Final-close selection accounts for {again.net-volume.net:.2f}¢ of the apparent return in this comparison.')
note(f'The selected phrases won YES {again.actual:.2f}% of the time versus {volume.actual:.2f}% in the wider set. Their midpoints also differed, {again.mid:.2f}¢ versus {volume.mid:.2f}¢. Repricing captures both changes. The matched difference has a 95% closing-week interval of {ci.loc["sorting_delta","low"]:+.2f}¢ to {ci.loc["sorting_delta","high"]:+.2f}¢. Only eight weeks contribute.')
detail(top,'Return identity in cents, actual YES in percent and sample counts')
detail(ci,'Paired closing-week bootstrap, 5,000 draws')
detail(per_call,'Returns by call and differences in cents')
note('These are historical diagnostics. Final close and final volume were unknown when the order would have been placed. No counterfactual quote enters model fitting.')"""),
('How much does the entry clock change the answer?',
 'Match the exact same tickers with valid quotes at both clocks. Move from the retrospective pre-close observation to the first UTC hour boundary at least six hours after listing. The payoff is identical on the matched pair. Prices, spreads and fees can change.',
 """clock=bridge.loc[['Matched at T−72','Matched at open +6']]
compare_plot(clock[['gap','half','net']].rename(columns={'gap':'Gross NO gap','half':'Half spread','net':'Net NO'}).T,'Moving the clock on identical contracts','Cents per contract · equal call weights',fmt='%+.2f')
left,right=clock.iloc[0],clock.iloc[1]
note(f'On {int(left.phrases)} matched phrases across {int(left.calls)} calls, switching clocks moves NO profit by {right.net-left.net:+.2f}¢. The midpoint gap changes by {right.gap-left.gap:+.2f}¢ and half spread by {right.half-left.half:+.2f}¢. The clock comparison is conditional on availability at both times.')
note(f'Across the entire MN sample with feasible NO prices, the open-plus-six diagnostic averages {bridge.iloc[-1].net:+.2f}¢. This averages phrases within each call. The Joint strategy instead selects at most one order, can pass, and uses only months after warmup. Its profit per opportunity is a separate statistic.')
detail(bridge,'Follow every change in cohort, timing and sample size')
note('Each row uses its own eligible quotes. The two matched rows are the controlled clock comparison. Rows on different populations should not be interpreted as independent causal effects.')""")]
TRADE_ADD.append(('Does limiting each call to five phrases create the result?',
 'Choose five priced, volume-qualified phrases at random without replacement in every call, then average the call returns. Repeat 20,000 times with seed 9821. This checks the cap separately from the ranking. Conditioning on quoted phrases makes this a diagnostic of selection.',
 """from combined.bridge import random_five,common_deadline,price_match
random_net=random_five(old)
same_clock=common_deadline(old)
checks=price_match(old)
fig,(ax,)=panels(height=3.4)
ax.hist(random_net,bins=55,color=BLUE)
ax.axvline(again.net,color=RED,lw=2,label=f'Final-close ranking {again.net:+.2f}¢')
ax.set(xlabel='Mean net NO cents per contract',ylabel='Simulations',title='Random five-phrase samples on the same calls')
ax.legend()
finish(fig)
lo,hi=np.quantile(random_net,[.025,.975])
note(f'The mean is {random_net.mean():+.2f}¢. The middle 95% of draws fall between {lo:+.2f}¢ and {hi:+.2f}¢. The highest draw is {random_net.max():+.2f}¢. This spread describes random selection within these calls, not uncertainty about future returns.')
note(f'All {checks["net"]} original priced rows reproduce, including {checks["bid"]} bids and {checks["ask"]} asks. Three more picks now have prices. Using one common cutoff per call, 72 hours before the earliest volume-qualified close, gives {same_clock.iloc[0].net:+.2f}¢ on the picks and {same_clock.iloc[1].net:+.2f}¢ on the wider set.')
detail(same_clock,'Common retrospective cutoff within each call')"""))
VALID_ADD=[
('Did completing the quote sample change the result?',
 'Compare the saved 1,198-history run with the complete four-per-call design. Both use the same six-hour rule and model settings. The complete run can start earlier after warmup, selects from more alternatives and refits on more calls. This is a coverage sensitivity check.',
 """import json
prior=json.loads((root/'combined/prefix_metrics.json').read_text())
prev=pd.DataFrame(prior['summary']).T
now=compare(v,f,RULES+['Vintage'])
change=pd.concat({'First 1,198':prev,'All 2,332':now},axis=1)
compare_plot(pd.DataFrame({'First 1,198':prev.per_event,'All 2,332':now.per_event}).loc[['Always NO','Tax','Base','Joint','Vintage']],'Quote coverage and simulated earnings profit','Cents per event · includes passes',fmt='%+.2f')
note(f'The Joint model went from {int(prev.at["Joint","fills"])} to {int(now.at["Joint","fills"])} purchases. Its net per opportunity moved from {prev.at["Joint","per_event"]:+.2f}¢ to {now.at["Joint","per_event"]:+.2f}¢. Both samples include previously studied periods. This update is not an independent holdout.')
detail(change,'Compare sample sizes, costs, directions and uncertainty')
note('Read MN-04 sections 11 and 12 to separate closing-time selection from entry timing. Keep the old screen as a record of discovery. Do not use its 25¢ return as an expected payoff.')""")]
