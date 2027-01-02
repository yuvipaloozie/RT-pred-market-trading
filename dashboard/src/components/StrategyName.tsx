import type { Strategy } from "../lib/paperAccounts";

export const strategyInk = {
  A2: "var(--control)",
  "A2-Protected": "var(--protected)",
  "S3-NO": "var(--model)",
  "S3-NO-6": "var(--model-six)",
  "S3-2": "var(--two-sided)",
} satisfies Record<Strategy | "S3-2", string>;

export function StrategyName({id, children}: {id:keyof typeof strategyInk; children:string}) {
  return <span className="strategy-name" data-strategy={id}>
    <i aria-hidden="true" style={{background:strategyInk[id]}}/>{children}
  </span>;
}
