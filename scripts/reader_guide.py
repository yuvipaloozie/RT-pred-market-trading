"""Reading notes paired with the executed cells of each research report."""
import nbformat as nb


START = {
    "0": "A contract might ask whether a movie will score above 70. At exactly 70, NO wins. One film can have many thresholds, called strikes, so we count films before judging the size of the sample.",
    "0.5": "A YES contract pays $1 if the event happens. If similar contracts trade at 60¢ but win only half the time, their average pricing gap is −10 percentage points. This report asks where that gap appears outside film.",
    "0.5b": "Buying NO means paying today for $1 if the event fails to happen. A 60¢ purchase that wins earns 40¢ before fees. A loss costs the full 60¢. Here we check earnings calls, broadcasts and awards separately.",
    "1–2": "A forecast can give a range of possible scores. CRPS scores that whole range against the final result. Lower is better. In the opening chart we subtract model error from market error, so a positive difference favors the model.",
    "2b": "A base rate is a forecast made before looking at the market. Version 2 adds facts about each film. Start with the forecast errors, then check whether a better score estimate changes the actual trades.",
    "3": "M2 adjusts market prices using past results. M3 also uses information about the film. A Brier loss is the squared difference between a probability and a 0 or 1 outcome. A smaller loss means a better forecast.",
    "6": "A 60¢ YES midpoint suggests a 60% chance. If 50 out of 100 comparable contracts win, buyers overestimated the outcome by 10 percentage points. The midpoint lies between the best buy and sell offers. A trader usually pays more to buy immediately.",
}

WEEK = {
    "0": "Below zero, YES won less often than the midpoint implied. The early gap narrows near close, but each date can include different films.",
    "0.5": "Look left of zero for expensive YES prices. Earnings calls stand out, but a few weeks of calls give much less evidence than the number of contracts suggests.",
    "0.5b": "Right of zero means buying NO earned money in this simulation. The positive media estimate rests on very few weeks, so read it alongside the adjusted test.",
    "1–2": "Negative values favor the market. Regime A combines the market with film information and comes closest to zero. Its interval allows either forecast to have a small advantage.",
    "2b": "The dots show how much error version 2 removed on the same films. The absolute error measures the single score prediction. CRPS assesses the full range of scores.",
    "3": "Right of zero favors M3. Each interval crosses zero, so these results cannot clearly distinguish the two forecasts. The trade results below also depend on which contracts each rule accepts.",
}

# Each archive row contains the question or reading instruction followed by
# the interpretation. The first setup cell has no chart except in Phase 0.
ARCHIVE = {
"0": [
    ("Count films first, then compare the center and tails of their scores.", "A crowded group of high scores can make a simple high forecast look good. Check performance against that starting point."),
    ("Find a price range and compare the spread with the transaction fee. The spread is the gap between the highest bid and lowest ask.", "A trader buying immediately pays the ask. A small apparent advantage at the midpoint can disappear on entry."),
    ("Compare the YES win rate with the quoted probability at each date. On the diagonal they agree.", "Points below the line mean YES won less often than its price suggested. Check how much evidence remains closer to settlement."),
    ("Each strike gives the chance of clearing one score. Combine those chances to estimate the score the market expects.", "A harder threshold should have a lower probability. Missing thresholds near the ends of the scale can shift the estimated score even when prices are in order."),
    ("The four groups run from the lowest trading volume to the highest. Compare the average outcome minus price in each group.", "The gap does not shrink steadily as volume rises. Total volume includes later activity, so a trader could not have used these groups at entry."),
    ("Read each coefficient as the change in pricing error associated with that input while the others stay fixed.", "An interval spanning zero leaves the direction uncertain. The regression alone cannot explain why traders set those prices."),
    ("Follow prices after a sudden move. A fade takes the opposite side in anticipation of a reversal.", "Compare midpoint and immediate purchase results. Much of the apparent reversal after an upward jump goes to trading costs."),
    ("Compare the return per dollar risked across the six rules. Taker means buying immediately at the available offer.", "The middle price range looks better than buying every NO. Selecting that range after comparing the rules makes this an exploratory result."),
    ("Each film adds its profit or loss on a fixed $1 stake. A rising line means accumulated gains.", "The ending value is a sum of dollar profits. Equal stakes mean that earlier gains do not increase later bets."),
    ("Separate films shown at festivals from other releases. Compare both the score difference and the contract pricing gap.", "A score measures the film as a whole. A contract pays only when a particular threshold is crossed, so the two errors can have different signs."),
],
"0.5": [
    ("Check the number of events in each category and the usual time between the quote and settlement.", "Many contracts can depend on one speech or ceremony. Treat each event as one source of evidence."),
    ("Compare the share of YES winners with the average price. Look for negative gaps across categories.", "The largest gap identifies a candidate for further study. It says nothing yet about the cost of buying NO."),
    ("Compare the midpoint return with what remains after crossing the spread and paying the fee.", "A category that turns negative at the offered price would need a better fill to earn money."),
    ("Find categories that combine positive returns with enough trading activity. Then compare their calibration curves.", "A busy market can still have a wide spread. Volume alone cannot tell us how many contracts were available at a particular price."),
    ("Read each square as the tendency of two categories to rise or fall together. Compare the combined profit line with the individual markets.", "A few shared months can produce an extreme correlation. The combined portfolio also uses winners selected from these same results."),
    ("For earnings calls, compare the frequency of mentions with prices and then remove the best events one at a time.", "Companies on the same reporting calendar may move together. The opening test keeps each reporting week together for that reason."),
    ("For speeches, check which price ranges earned money and how quickly that advantage changes when large winners drop out.", "Many possible words can appear in the same broadcast. The number of broadcasts matters more than the number of words being traded."),
    ("Compare awards prices with actual wins. Check how much of the volume came from the biggest ceremonies.", "One heavily traded award can dominate volume while contributing only one event to the return calculation."),
],
"0.5b": [
    ("Start with the event counts and price observations available in each category.", "The three markets run on different calendars. Their busiest trading periods can occur at very different times before settlement."),
    ("Read each column as a category. Compare prices, contract volume and how long the markets stayed open.", "On a base-ten log scale, a one-unit increase in volume means ten times as many contracts changed hands."),
    ("Compare half the spread with the fee in each price range. Half the spread is the extra cost of buying at the ask instead of the midpoint.", "A higher hurdle means the forecast must be more accurate to cover the cost of entry."),
    ("Follow the return on NO as the entry time moves toward settlement. The interval shows how much the estimate varies across resampled events.", "Look for several nearby dates with similar returns. A single peak is easy to find by trying many entry times."),
    ("Choose an entry time and read across price ranges. Each square represents that combination of price and timing.", "A strong square with very few observations can reflect one exceptional event. Check nearby squares before drawing a conclusion."),
    ("On a calibrated curve, contracts priced at 40¢ win about 40% of the time. Below the diagonal, YES wins less often.", "The Brier loss averages squared probability mistakes. Lower loss can coexist with a costly error in one narrow price range."),
    ("Compare the direction of each predictor across categories while holding the remaining inputs fixed.", "A coefficient that changes sign across categories gives little support for one rule that applies everywhere."),
    ("Follow the price after a jump. A move back toward the earlier price indicates a reversal.", "To profit from the reversal a trader must cover the spread and fees. A change in the midpoint alone overstates the amount available."),
    ("Start at zero winners removed. Move right to see how the return changes as the best events disappear.", "Check the cost assumptions separately. Removing winners at midpoint prices can give a different result from paying the spread."),
    ("Compare cumulative returns at a posted price and at an immediately available price. The table summarizes the same categories.", "A posted order can go unfilled. Treat the original GO labels as screening decisions and check the weekly estimates above before relying on them."),
],
"1–2": [
    ("Check the number of historical films and the smaller set with actual market quotes.", "Training films teach the model about scores. Only films with market prices can tell us how the forecast compared with traders."),
    ("Compare the years represented in the training data and the scores of films that later received markets.", "If the traded films have a different score distribution, a model trained on the wider catalog can miss systematically."),
    ("Compare typical scores by studio and genre. The pageview curves track public attention as release approaches.", "A jump in attention measures interest. Its direction alone tells us little about whether critics will like the film."),
    ("Look for higher correlation and lower CRPS. The ROC curve shows how well a model separates films above and below the Fresh threshold.", "Ranking films correctly and estimating their exact probabilities are different tasks. A strong ranking can still produce poor contract prices."),
    ("The diagonal of the confusion matrix counts correct classifications. Compare training and evaluation errors as the sample grows.", "If training error keeps falling while evaluation error rises, the model is learning details that fail to generalize."),
    ("For each film, compare the predicted range with the recorded score. A wider range means the model was less certain.", "An individual example shows how the forecast can miss. The next comparison gives every available film a turn."),
    ("A positive Brier skill score means the model reduced squared forecast error relative to the market. Compare dates and uncertainty bars.", "An interval spanning zero allows a tie with the market. A different mix of films at each date can also change the result."),
    ("Compare models as groups of inputs are added. The weights show which inputs the model uses most on its own scale.", "Large weights can reflect units or overlapping predictors. Look for lower error on later films before crediting a feature."),
    ("Compare market calibration alone with the combined model, then examine films where the two forecasts disagree most.", "Market calibration accounts for much of the improvement here. A large disagreement by itself gives little reason to overrule the market."),
    ("Compare the same forecast on festival films and other releases. Early screenings can give traders information that the model lacks.", "A festival label is only a rough proxy. It cannot establish how many reviews were public when a quote appeared."),
    ("Regime B updates a forecast as simulated reviews arrive. Compare the error curves as the review count grows.", "The first critics may differ from those who review later. These simulated paths show sensitivity to that assumption and need validation with dated reviews."),
],
"2b": [
    ("Check how many films have historical features and how many also have market quotes.", "The smaller group determines how precisely we can measure value for trading."),
    ("Read the source table before the correlations. A fact is usable only when we can establish that it was public before the forecast.", "A useful-looking relationship can arise from information added after release. The later replay discards inputs without adequate timestamps."),
    ("Follow the same films across three rounds of changes. MAE is the average distance in score points between forecast and result.", "A drop in MAE means the typical prediction moved closer to the actual score. Repeatedly checking the same films can favor the last version tried."),
    ("Compare forecast error across all twelve methods. A ROC curve closer to the upper left separates Fresh and Rotten outcomes more reliably.", "The best result among twelve attempts can flatter the winner. Test the chosen method on new films before treating its lead as durable."),
    ("Follow the training and evaluation curves as the model takes more steps, then compare performance with more training films.", "When the evaluation curve flattens, extra training steps add little. A gain from more films points to a different way to improve."),
    ("Dots near the diagonal indicate accurate scores. Check the trade comparison beneath the plots for a change in actual decisions.", "The updated model reduces score error. At seven days, market prices still explain most of the trading forecast, so the gain in scores brings little change to the rule."),
],
"3": [
    ("Check the number of films available at each date. The numbers of contracts and films differ because each film has several thresholds.", "This study sizes positions in settlement order. The later replay in Phase 6 tracks cash while other positions remain open."),
    ("Compare the forecast skill curve with the return curve. T−7 means seven days before close.", "A model can improve accuracy on many small decisions yet lose money on the few trades it selects."),
    ("Each line starts with the same balance. The lower chart measures the fall from each strategy’s own previous high.", "A strategy that finishes ahead can still have a deeper temporary loss. Compare the path as well as the final balance."),
    ("Follow the result from midpoint pricing through fees and the cost of buying immediately. Then add extra cents to each purchase.", "Where the return crosses zero, the simulated trading advantage has disappeared. Actual fills could be worse."),
    ("Compare results within years, price ranges and sides of the trade. Look for groups with few films.", "A profitable total can depend on a single period. Small groups provide little evidence about whether the result will repeat."),
    ("Compare festival exclusions first. Then read the matched table, where the trading rules use common price and spread limits.", "Training again without festival films can change other predictions too. Simply deleting festival trades gives a different comparison."),
    ("Each square combines a minimum estimated profit and a Kelly multiplier. Kelly sizing risks a larger share of money when the forecast implies a larger advantage.", "A broad area of similar returns is less sensitive to small setting changes than one isolated peak. Both use the same historical sample."),
    ("Compare splitting one film budget across thresholds with increasing the total budget. Sharpe measures average excess return relative to its variability.", "Multiple bets on a film share the same final score. A bigger return from risking more cannot establish that the second strike improved selection."),
    ("Remove the most profitable films one at a time. The individual bars show which results drive the change.", "A steep drop means much of the gain came from a few releases. This test does not estimate how often similar winners will appear."),
    ("The first chart randomizes which side to buy. The second repeatedly draws films from the observed sample and recalculates the return.", "A random buyer still pays fees. Beating that buyer is an easier test than beating a useful trading rule. A printed zero means no sampled trial was as extreme at the displayed precision."),
    ("Each simulated path uses past film returns. The two-stage version also changes which past films supply the returns for each path.", "These paths show how the order and mix of past outcomes affect losses. They cannot reveal a new type of market shock."),
    ("Read one row per position. Check the price, amount risked and payout against the change in the account balance.", "This ledger covers the earlier all-listed simulation. Festival exclusions, order size limits and the timing of cash release change the balance in later studies."),
],
}

# Existing Phase 6 introductions already explain each design. Pair them with
# a reading of the displayed evidence, including the direction of comparisons.
CURRENT = [
    "Use A2 as the starting balance path. Light, Half and Steps buy the same contracts but risk less on some of them. All three finished below A2, so the next table checks whether the model at least chose good times to cut risk.",
    "A negative difference against flat means the timing rule trailed a constant stake with the same average target. Each interval crosses zero, so the data also allow a modest benefit from timing.",
    "Lower Brier and log loss mean smaller probability mistakes. AUC measures whether winners rank above losers. The film model alone trails market prices. Adding it to the price model reduces average Brier loss slightly, with an interval that includes zero.",
    "The weight describes how much the combined forecast changes when the film estimate moves. Check the coverage counts below it. Only a subset of trades had dated production or editing history.",
    "Compare A1 with A2 to isolate the second threshold, then S3-1 with S3-2. S3-L allows twice as much risk per film, so a difference there combines sizing and exposure.",
    "Read the balance above and the decline from the previous high below. A drawdown of zero means the balance is at its high. A deeper trough means a larger loss from that high.",
    "Compare the old and expanded samples using the same rule. Adding missing films can change both the trades and the history that later models learn from.",
    "Read across a row to find the most common first entry day. The next chart separates one and two positions per film. A two-strike rule can still buy one when only one qualifies.",
    "A positive difference favors the first rule named. A2 gained over A1 in this sample, but the test adjusted for all five comparisons leaves meaningful uncertainty about that gain.",
    "Films seen counts the films with observations. Proxy pass counts those that also passed the historical screen. Neither number establishes that a live order would have passed the review check.",
    "A2 earned the most per film. S3-NO earned slightly more per contract, but it took fewer trades. The intervals describe historical variability after choosing the rules.",
    "The largest midpoint decline for A2 reached 13.42%, compared with 11.73% at cost. More than 99% of open position days had a quote within 24 hours. All three balances reconcile at settlement.",
    "The 54 busy opportunities earned more on average than the 64 quiet ones. The four-week intervals include zero for every change. Listings grew over time, and the A2 difference nearly vanished after adjusting for a linear time trend. Using 13-week blocks instead produces positive adjusted intervals for the two ML rules, but leaves just 11 blocks. The conclusion depends on the sampling assumptions.",
    "YES lost $676.22 across five films. Allowing it also changed NO positions and subsequent sizing, leaving S3-2 $1,118.68 behind S3-NO. Five films provide little evidence about future YES opportunities. Price errors alone cannot identify the motives of traders.",
    "The market midpoint scored better on YES. NO forecasts roughly tied the market. Several thresholds on the same film can move together, so the film count matters more than the number of quotes.",
    "Increasing the required edge did not reliably improve returns. At 8 cents or more there were no qualifying YES films. The two accounts then behaved identically.",
    "A 10% total cap limited A2 to about half its original peak exposure. Sharpe rose from 1.21 to 1.36 on this sample. Treat that result as a hypothesis for a forward test.",
    "A2 stayed profitable in every scenario. Both ML accounts lost money in the narrower 45 to 75 cent window. Strike selection and overall profit answer different questions.",
    "At 250 contracts per strike and 2 cents of slippage, raising the A2 film budget from 3% to 10% added only about one percentage point of total return.",
    "Fixed profit targets, scheduled exits and both fair-value rules reduced returns across all three accounts. Large adverse moves were the more promising reason to sell.",
    "The 25 cent trigger led the fixed stops. The 60% decline led the percentage stops, right at the edge of the range tested. A 60% trigger is a price change on one contract. It does not cap the loss on the account.",
    "With a 30 cent trigger, A2 returned 63.77% using original orders and 61.54% after resizing. Freeing cash does not automatically increase returns.",
    "At 100 contracts and 2 cents worse, the A2 advantage from the 60% trigger fell below one percentage point. Execution matters even when entry assumptions stay fixed.",
    "The 60% trigger earned more than holding in both periods for all three accounts. These accounts share films. Treat this as one research finding to check on new listings.",
    "All three accounts beat holding from 50% through 60% under standard fills. At 65% the A2 gain nearly disappeared. At 80% and 90% all three trailed holding. On A2, 41 of 51 sales under the 60% rule lost more than 60% of the purchase price. The median decline was 81.8% before fees.",
    "The 60% stop raised returns and reduced drawdown in all 14 matched settings. S3-NO at half Kelly had the strongest historical Sharpe, 1.82. These comparisons reuse the same films, and no improvement survived adjustment across 96 exit comparisons. End the search here. Keep settlement as the control and evaluate the fixed rule on new films before changing the strategy.",
    "A2 led at the original prices. Under the 100-contract limit with 5¢ worse fills, Price finished $11 ahead. A2’s lead depends on execution.",
    "Random strikes also made money on average. Only 9 of 10,000 random selections matched A2 on its chosen dates and budgets. This comparison says nothing about whether those dates were unusually favorable.",
    "T21 trailed A2 by about $16 per opportunity overall. It led by about $16 on the 66 shared films. Both intervals include zero.",
    "Compare the two balances within a row to see the effect of settlement accounting. Moving between rows also changes the selection rule. The original dollar-per-film figures measure average trade performance, not account growth.",
    "In this earlier one-strike study all four rules took the same trades. Compare profit with drawdown, the largest fall from a previous high. Lower stakes reduced both here.",
    "Read the difference against flat to check the timing decision alone. The intervals span zero, so the data cannot establish whether targeting specific trades helped.",
    "A higher threshold makes the veto harder to trigger. Compare how often it blocked a winner with how often it prevented a loss, then check the dollars attached to each.",
    "Compare each veto with A in the same date column. The seven-day test gave up more profit on winners than it saved on losses. Compounding also changed the amounts available later.",
    "The random trials show what could happen by skipping equally many trades without the forecast. The 20¢ veto trailed most trials, and removing any one film still left it behind A.",
    "Read the vertical scale in dollars. The 100-contract ceiling often limits a position before the account reaches its 3% risk limit. That makes this study different from the larger orders above.",
    "The bars above zero show dollars saved. The bars below zero show profits forgone. Compare their lengths within each pair to see whether the veto paid for itself.",
    "Hold the contract limit fixed to compare adverse price moves. Hold the price move fixed to compare available size. The largest profits require far more contracts than the small-order test assumes.",
    "Start each line at the same $2,500 account size. A step occurs when a film settles. The table also reports how many eligible films each rule skipped, through the difference between opportunities and trades.",
    "The right panel measures M3 minus its comparator. An interval spanning zero leaves room for either to lead. An exact zero can occur when two forecasts choose the same contracts at the same size.",
    "Positive values mean the earlier midpoint was higher. The same contract often became cheaper, particularly between fourteen and five days out. Buying and selling at those two midpoints was never guaranteed.",
    "Read the table by decision type. In the plots a dot below zero means M3 still trails after removing that film. If all dots stay on one side, no single film explains the ranking.",
    "Read across a row to vary available size, then down a column to worsen the price. Each square shows the resulting percentage return. The requested and filled contract totals tell you how often size mattered in aggregate.",
    "Where the dashed line sits above a dot, the order exceeds the previous day’s entire trading volume. A dot above the line still gives no guarantee that the order could fill at one price.",
    "Compare the first two rows for the effect of available quantity. In the bar chart each pair shares a film budget, so its difference comes from how the rule divides that budget.",
    "Read right of zero for a gain from M3. If the interval includes zero, the evidence also allows no improvement. The checks below explain why the model still needs observations collected after fixing the rule.",
]


def annotate(book, phase):
    """Add readable notes to both the notebook and its standalone HTML export."""
    book.cells[0].source += "\n\n" + START[phase]
    cells = []
    if phase == "6":
        begin = next(i for i,c in enumerate(book.cells)
                     if c.cell_type == "markdown" and c.source.startswith("## Four ways to use the forecast"))
        notes = iter(("", note) for note in CURRENT)
    else:
        begin = 1
        notes = iter([("Each dot is an average. The horizontal bar shows a 95% interval from repeatedly drawing whole weeks. The vertical line marks no difference.", WEEK[phase]), *ARCHIVE[phase]])
    for i, cell in enumerate(book.cells):
        if cell.cell_type != "code" or i < begin:
            cells.append(cell)
            continue
        before, after = next(notes)
        if before:
            cells[-1].source += "\n\n"+before
        cells.append(cell)
        cells.append(nb.v4.new_markdown_cell(after))
    if next(notes,None) is not None:
        raise ValueError(f"Reader notes out of sync for phase {phase}")
    book.cells = cells
