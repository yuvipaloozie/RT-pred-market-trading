# Four paper strategies under tougher fills

**A2 led across the full sample. T21 led on the films all four strategies traded.** The difference depends on which films each rule enters and how much cash it commits. Neither ranking establishes a reliable winner.

Each simulation starts with $10,000, pays whole-order fees and waits for settlement before reusing cash. Figures below are net profit in dollars. The base replay reproduced every stored entry, quantity, fee, profit and balance in [the earlier study](data/early.json) for these four rules.

| Scenario | A2 | Price | S3-NO | T21 |
|---|---:|---:|---:|---:|
| All 118 opportunities, skips count as zero | 5,886.91 | 5,075.88 | 4,187.70 | 4,050.35 |
| Exclude the 20 films before Price and T21 trained | 4,323.13 | 3,590.77 | 3,325.66 | 2,670.29 |
| Shared 66 films only | 3,087.18 | 2,943.71 | 2,681.76 | 4,138.49 |
| All films, pay 2¢ more per contract | 4,008.96 | 3,358.02 | 2,953.44 | 2,855.70 |
| All films, 100 contracts per order and 2¢ more | 1,155.28 | 1,130.00 | 812.72 | 950.67 |
| All films, 100 contracts per order and 5¢ more | 635.38 | 646.63 | 406.63 | 610.44 |

The base case assumes ample liquidity. With the 100-contract limit and 2¢ worse prices, A2’s lead over Price falls from $811.03 to $25.28. At 5¢ it trails by $11.25. These are assumptions about execution. Historical daily quotes cannot verify immediate fills.

## What changes the ranking?

- **Film choice.** A2 and Price each traded 108 films, S3-NO traded 89 and T21 traded 84. On the 66 shared films we restarted each account, retaining its own entry dates and strikes. This retrospective subset depends on all four decisions and cannot serve as an entry rule.
- **Timing.** Starting ten days before close instead of fourteen put T21 first at $4,619, ahead of A2 at $4,540. Ending seven days before close while keeping the original start put A2 first at $6,623.
- **Price filters.** Raising the expected profit requirement from 3¢ to 5¢ cut Price profit to $3,210 and T21 to $3,816. The 2¢ maximum spread favored T21 and Price. Those two rules can only reject contracts from their original two forecast candidates. A2 and S3-NO can rank all quotes passing the tighter spread. This limits the comparability of the spread test.

## How strong is the evidence?

Across all films, T21 earned $15.56 less per film than A2. The pointwise 95% interval runs from −$45.36 to +$15.99. On shared films it earned $15.93 more, with an interval from −$12.73 to +$43.03. We kept each film’s positions together and resampled 28-day closing blocks 10,000 times. The full sample had 33 occupied blocks. No base comparison passed a 5% two-sided block sign-flip test after Holm adjustment for six pairs. Sign flips assume symmetric block differences. These tests hold forecasts and realized position sizes fixed and omit uncertainty from earlier strategy selection.

We also randomized eligible NO thresholds 10,000 times within the same film and entry date. Each replacement kept the original leg’s spending limit and paid recalculated fees on whole contracts. A2’s random alternatives averaged $3,620. Only 9 of 10,000 matched or beat its $5,887. This tests threshold choice conditional on the original timing and budgets. It does not test whether the strategy can find profitable films prospectively. Alternative paths do not compound.

See [the full results](data/four_stress.json), [the replay script](scripts/four_stress.py) and [the tests](tests/test_four_stress.py). The results use frozen study run `5faa84842570b919` and seed `82146`.
