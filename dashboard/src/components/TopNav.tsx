"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Home,
  Layers,
  Moon,
  RefreshCw,
  Sun,
} from "lucide-react";
import { fmtTimeAgo } from "../lib/format";

export type ActiveTab = "overview" | "scanner" | "ledger" | "history";

interface TopNavProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  lastScannedAt: string | null;
  openOrdersCount: number;
  upcomingCount: number;
  isScanning: boolean;
  scanUnavailable: boolean;
  onRunScan: () => void;
}

export function TopNav({
  activeTab,
  onTabChange,
  lastScannedAt,
  openOrdersCount,
  upcomingCount,
  isScanning,
  scanUnavailable,
  onRunScan,
}: TopNavProps) {
  const [isDark, setIsDark] = useState(false);

  useEffect(() => {
    const frame = requestAnimationFrame(() => setIsDark(document.documentElement.classList.contains("dark")));
    return () => cancelAnimationFrame(frame);
  }, []);

  const toggleTheme = () => {
    const next = !isDark;
    setIsDark(next);
    document.documentElement.classList.toggle("dark", next);
    try {
      localStorage.setItem("rtq-theme", next ? "dark" : "light");
    } catch {}
  };

  const liveTabs: {
    id: ActiveTab;
    label: string;
    count?: number;
    icon: typeof Home;
  }[] = [
    { id: "overview", label: "Home", icon: Home },
    { id: "scanner", label: "Scanner", count: upcomingCount, icon: Activity },
    { id: "ledger", label: "Ledger", count: openOrdersCount, icon: Layers },
  ];

  const isResearchActive = activeTab === "history";

  return (
    <header className="sticky top-0 z-30 bg-[var(--chrome)] text-[var(--chrome-ink)]">
      <div className="mx-auto flex h-[76px] max-w-[1400px] items-center justify-between gap-4 px-4">
        <button
          type="button"
          onClick={() => onTabChange("overview")}
          className="flex items-center gap-2.5 text-left"
        >
          <svg
            width="26"
            height="26"
            viewBox="0 0 26 26"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
          >
            <path
              d="M4 6H10.5L14 11.5L17.5 6H22L16.2 14L22.5 21H17L13.5 16L9.5 21H4L10.5 13.5L4 6Z"
              fill="#FFFFFF"
            />
            <circle cx="20.5" cy="6.5" r="2.5" fill="var(--lime)" />
          </svg>
          <span className="text-[21px] font-semibold tracking-[-0.02em] text-white">
            RT Quant
          </span>
        </button>

        {/* Centered floating white nav bar with clear Live | Backtest separation */}
        <nav
          aria-label="Primary views"
          className="hidden items-center gap-1 rounded-xl bg-white p-1 lg:flex"
        >
          {liveTabs.map((t) => {
            const active = activeTab === t.id;
            const Icon = t.icon;
            return (
              <button
                key={t.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => onTabChange(t.id)}
                className={`flex items-center gap-2 rounded-lg px-4 py-2.5 text-sm transition-colors duration-150 ${
                  active
                    ? "bg-[#000] text-white"
                    : "text-[#374151] hover:bg-[#f1f4f6] hover:text-[#000]"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{t.label}</span>
                {t.count !== undefined && (
                  <span
                    className={`tabular-nums text-[11px] font-semibold ${
                      active ? "text-[#96ed6b]" : "text-[#6b7280]"
                    }`}
                  >
                    {t.count}
                  </span>
                )}
              </button>
            );
          })}

          <span className="mx-1 h-5 w-px bg-[#e2e7eb]" aria-hidden="true" />

          <button
            type="button"
            aria-current={isResearchActive ? "page" : undefined}
            onClick={() => onTabChange("history")}
            className={`flex items-center gap-2 rounded-lg px-4 py-2.5 text-sm transition-colors duration-150 ${
              isResearchActive
                ? "bg-[#000] text-white"
                : "text-[#374151] hover:bg-[#f1f4f6] hover:text-[#000]"
            }`}
          >
            <BarChart3 className="h-4 w-4" />
            <span>Backtest</span>
          </button>
        </nav>

        <div className="flex items-center gap-2.5">
          <span className="hidden text-[12px] text-[#9aa3b2] xl:inline tabular-nums">
            {fmtTimeAgo(lastScannedAt)}
          </span>

          <button
            type="button"
            title="Check settlements, stops and entries for all three paper accounts"
            onClick={onRunScan}
            disabled={isScanning || scanUnavailable}
            style={{
              backgroundColor: "var(--mint)",
              color: "#0a1806",
            }}
            className="inline-flex h-9 items-center gap-2 rounded-lg px-3.5 text-[13px] font-semibold transition-opacity duration-150 hover:opacity-90 disabled:opacity-60"
          >
            <RefreshCw className={`h-4 w-4 ${isScanning ? "animate-spin" : ""}`} />
            <span>{isScanning ? "Scanning..." : "Scan Kalshi"}</span>
          </button>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[#262c36] bg-[#161a20] text-[#cbd5e1] transition-colors duration-150 hover:bg-[#222832] hover:text-white"
          >
            {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Mobile tab bar */}
      <div className="flex items-center justify-around overflow-x-auto border-t border-[#1e232c] px-1 py-2 lg:hidden">
        {[...liveTabs, { id: "history" as ActiveTab, label: "Backtest" }].map((t) => {
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              aria-current={active ? "page" : undefined}
                onClick={() => onTabChange(t.id)}
              className={`shrink-0 rounded-lg px-1.5 py-2 text-[12px] font-medium transition-colors ${
                active
                  ? "bg-white text-[#000]"
                  : "text-[#9aa3b2] hover:text-white"
              }`}
            >
              {t.label}
              {"count" in t && t.count !== undefined ? ` (${t.count})` : ""}
            </button>
          );
        })}
      </div>
    </header>
  );
}
