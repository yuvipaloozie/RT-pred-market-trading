import type { ActiveTab } from "./TopNav";

const introductions = {
  overview: "This desk simulates trades. Scan Kalshi refreshes three independent $10,000 accounts on demand. Only a scan can update prices, trigger stops or book trades.",
  scanner: "Choose a film to compare its score thresholds. A signal is an estimate. Check the paper ledger for actual simulated fills.",
  ledger: "Each row is one simulated order. Choose a trade to see its order details. Pending stops await a later bid.",
  history: "An out-of-sample backtest replays earlier markets using forecasts made from preceding data. These studies assume fills and can overstate what a trader could earn.",
};

export function ReadingGuide({ tab }: { tab: ActiveTab }) {
  return (
    <details className="my-3 text-sm text-[var(--ink-secondary)]">
      <summary className="w-fit font-medium text-[var(--ink)]">How to read this view</summary>
      <p className="mt-3">{introductions[tab]}</p>
      <div className="my-3 grid gap-3 leading-relaxed md:grid-cols-2">
        <p><strong>YES and NO.</strong> For a 70% threshold, YES wins above 70% and NO wins at 70% or below. A winning contract pays $1. At 60¢, a win earns 40¢ and a loss costs 60¢ before fees.</p>
        <p><strong>Price and edge.</strong> The midpoint sits halfway between the best bid and ask. Edge is the estimated win probability minus purchase price and fees. A taker accepts the current quote. A maker waits for another trader.</p>
        {tab === "history" ? <>
          <p><strong>Timing and risk.</strong> T−7 means seven days before market close. Daily marks include changes in the value of open positions. Settlement equity recognizes gains and losses when contracts settle. Max DD is the largest percentage drop from a previous equity high.</p>
          <p><strong>Forecast scores.</strong> Lower Brier score and log loss indicate more accurate probabilities. AUC measures how well forecasts rank winners ahead of losers. An AUC of 0.5 is chance ranking.</p>
          <p><strong>Evidence.</strong> A difference interval that includes zero leaves the advantage uncertain. Adjusted p-values account for testing several rules. Size and consistency matter alongside statistical significance.</p>
          <p><strong>Trade size.</strong> A Kelly stake uses estimated win probability and payoff to set the amount at risk. A cap limits the combined stake on a film even when the strategy buys two thresholds.</p>
        </> : <>
          <p><strong>Before reviews.</strong> The scanner checks for published critic reviews. Missing or uncertain review data can block a film. Early prices may change before a trade could fill.</p>
          <p><strong>Paper accounts.</strong> Each film gets up to 3% of its account across two NO strikes. All three scan from 14 to 5 days before close, at 35–92¢. Open positions use the latest NO bid. Missing quotes retain the last bid or the entry price if there is no bid yet.</p>
          <p><strong>Exits.</strong> A2 Control holds to settlement. Both protected accounts trigger when the NO bid drops at least 60% below entry. A 50¢ purchase triggers at 20¢. The next available bid on a later scan can be lower. No take-profit applies.</p>
          <p><strong>Capital.</strong> Simulated fills include fees. Sale proceeds can fund later entries. Each paper balance is separate from previous tests and real funds.</p>
        </>}
      </div>
    </details>
  );
}
