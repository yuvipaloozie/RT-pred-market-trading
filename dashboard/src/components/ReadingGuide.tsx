import type { ActiveTab } from "./TopNav";

const notes = {
  overview: [
    ["Account value", "Cash plus the latest bids for open positions. A missing bid leaves the previous mark in place, or the entry price if no bid exists."],
    ["Order size", "Paper orders assume full fills. Green shows how much of each paper order the entry quote covered. Stripes show the excess or a missing quote size."],
    ["Allocation", "Each account starts with $10,000. Up to two strikes share a 3% film cap. S3-NO Protected 6% raises only that cap to 6%. Half Kelly can size either model account below its cap."],
    ["Monitoring", "Scan Kalshi checks all accounts for entries, stops and settlements. Between scans, open positions keep their last recorded values."],
  ],
  scanner: [
    ["Market score", "The quoted prices imply a possible final critic score. This estimate differs from the chance of winning a specific contract."],
    ["Entry rules", "The scanner checks films 14 to 5 days before close. It requires zero verified critic reviews and a NO price of 35 to 92¢."],
    ["Quotes", "The bid is the best price a buyer offers. The ask is the lowest price a seller accepts. The midpoint lies halfway between them."],
    ["Size", "Available shows how many NO contracts the quote offered at the scan. Held counts open contracts in the selected account."],
  ],
  ledger: [
    ["Open profit or loss", "The last NO bid values each open position. The cost includes the entry fee. Closed results include any exit fee."],
    ["Stops", "A 50¢ purchase triggers at a bid of 20¢ or less. A protected account sells at the next positive bid on a later scan before close."],
    ["Settlement", "The control holds every position until the exchange confirms the result. Each winning contract pays $1."],
    ["Order size", "A simulated order can exceed the quantity available at entry. Select a row to compare the two."],
  ],
  history: [
    ["Historical tests", "A backtest replays past markets and assumes orders could fill. Each of the four paper accounts starts tracking at its own first scan."],
    ["Risk", "Drawdown measures the fall from a previous peak. Sharpe compares average excess return with the variability of returns."],
    ["Timing", "T−7 means seven days before close. Daily valuations include open positions. Settlement accounting holds them at cost."],
    ["Sizing", "Kelly uses the estimated win probability and payout to size a trade. Half Kelly uses half that amount before limits."],
    ["Forecast quality", "Lower Brier scores and log loss mean smaller probability errors. AUC measures ranking. Chance ranking scores 0.5."],
    ["Uncertainty", "An interval that includes zero leaves the difference uncertain. Adjusted p-values account for multiple comparisons."],
  ],
};

export function ReadingGuide({ tab }: { tab: ActiveTab }) {
  return <details className="reading-guide">
    <summary>Guide</summary>
    <p>For a film with a 70% threshold, YES wins above 70%. NO wins at 70% or below.
      A winning 60¢ contract earns 40¢ before fees. A losing one costs 60¢.</p>
    <dl>{notes[tab].map(([term, meaning])=><div key={term}><dt>{term}</dt><dd>{meaning}</dd></div>)}</dl>
  </details>;
}
