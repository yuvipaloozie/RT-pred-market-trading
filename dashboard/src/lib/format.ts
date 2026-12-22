export function fmtCents(prob: number | null | undefined, digits = 1): string {
  if (prob === null || prob === undefined || Number.isNaN(prob)) return "--";
  return `${(prob * 100).toFixed(digits)}¢`;
}

export function fmtSignedCents(prob: number | null | undefined, digits = 1): string {
  if (prob === null || prob === undefined || Number.isNaN(prob)) return "--";
  const val = prob * 100;
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(digits)}¢`;
}

export function fmtUsd(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(val);
}

export function fmtSignedUsd(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  const abs = fmtUsd(Math.abs(val), digits);
  if (val > 0) return `+${abs}`;
  if (val < 0) return `-${abs}`;
  return abs;
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return `${(val * 100).toFixed(digits)}%`;
}

export function fmtCompact(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return new Intl.NumberFormat("en-US", {
    notation: "compact",
    maximumFractionDigits: 1,
  }).format(val);
}

export function fmtTimeAgo(iso: string | null | undefined): string {
  if (!iso) return "Never";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  const diffSec = Math.max(0, Math.floor((Date.now() - dt.getTime()) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return dt.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

export function embargoLabel(status: string | null | undefined): {
  text: string;
  tone: "positive" | "warning" | "negative" | "neutral";
} {
  switch (status) {
    case "PRE_EMBARGO_WINDOW":
      return { text: "Pure Pre-Embargo", tone: "positive" };
    case "TOO_EARLY":
      return { text: "Watchlist (>14d)", tone: "neutral" };
    case "POST_EMBARGO_RT_LIVE":
      return { text: "Post-Embargo (RT Live)", tone: "negative" };
    case "RT_UNVERIFIED":
      return { text: "RT Unverified (Blocked)", tone: "warning" };
    case "FESTIVAL_REGIME_B":
      return { text: "Festival → Regime B", tone: "warning" };
    case "EMBARGO_IMMINENT":
      return { text: "Embargo soon (<5d)", tone: "warning" };
    case "POST_EMBARGO":
      return { text: "Post-Embargo", tone: "negative" };
    default:
      return { text: "Pending", tone: "neutral" };
  }
}

export function rejectLabel(reason: string): string {
  switch (reason) {
    case "rt_reviews_live":
      return "RT reviews live";
    case "rt_status_unverified":
      return "RT unverified";
    case "festival_regime_b":
      return "Festival → B";
    case "too_early_watchlist":
      return "Watchlist (>14d)";
    case "post_embargo":
      return "Post-embargo";
    case "outside_t14_t5_window":
    case "outside_t14_t7_window":
      return "Outside T-14..T-5";
    case "spread_over_6c":
      return "Spread > 6¢";
    case "price_outside_35_92c":
      return "Outside 35-92¢";
    case "edge_below_3c":
      return "Edge < 3¢";
    case "zero_kelly_size":
      return "Zero Kelly";
    default:
      return reason || "Filtered";
  }
}
