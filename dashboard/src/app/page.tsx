"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertCircle } from "lucide-react";
import { TopNav, type ActiveTab } from "../components/TopNav";
import { KovaultOverview } from "../components/KovaultOverview";
import { LiveScannerView } from "../components/LiveScannerView";
import { PaperLedgerView } from "../components/PaperLedgerView";
import { HistoricalTradesView } from "../components/HistoricalTradesView";
import type { HistoricalTrade, OverviewResponse, ResearchSummary } from "../lib/types";

export default function DashboardPage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("overview");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [historicalTrades, setHistoricalTrades] = useState<HistoricalTrade[]>([]);
  const [research, setResearch] = useState<ResearchSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [isSettling, setIsSettling] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [ovRes, histRes, resRes] = await Promise.all([
        fetch("/api/overview", { cache: "no-store" }),
        fetch("/api/historical-trades", { cache: "no-store" }),
        fetch("/api/research", { cache: "no-store" }),
      ]);
      if (!ovRes.ok) throw new Error(`API returned ${ovRes.status}`);
      const ovData: OverviewResponse = await ovRes.json();
      setOverview(ovData);
      if (histRes.ok) {
        const hData = await histRes.json();
        setHistoricalTrades(hData.trades || []);
      }
      if (resRes.ok) {
        const rData: ResearchSummary = await resRes.json();
        setResearch(rData);
      }
    } catch (e) {
      setError(
        e instanceof Error
          ? `${e.message}. Make sure scripts/run_api_server.py is running on port 8010.`
          : "Could not reach the local RT-Quant API."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 4500);
  };

  const handleRunScan = async () => {
    setIsScanning(true);
    try {
      const res = await fetch("/api/scan", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Scan failed");
      await loadData();
      showToast(
        `Scanned ${data.n_events} films (${data.n_signals} S3 signals, ${data.n_orders_logged} new orders).`
      );
    } catch (e) {
      showToast(e instanceof Error ? e.message : "Live scan failed.");
    } finally {
      setIsScanning(false);
    }
  };

  const handleCheckSettlements = async () => {
    setIsSettling(true);
    try {
      const res = await fetch("/api/settle", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Settlement check failed");
      await loadData();
      const n = data.settled_orders?.length || 0;
      showToast(
        n > 0
          ? `Settled ${n} finalized order${n === 1 ? "" : "s"}.`
          : "No open orders have finalized yet."
      );
    } catch (e) {
      showToast(e instanceof Error ? e.message : "Settlement check failed.");
    } finally {
      setIsSettling(false);
    }
  };

  return (
    <div className="min-h-screen bg-[var(--chrome)] text-[var(--ink)]">
      <TopNav
        activeTab={activeTab}
        onTabChange={setActiveTab}
        lastScannedAt={overview?.portfolio.last_scan?.scanned_at || null}
        openOrdersCount={overview?.portfolio.open_orders || 0}
        upcomingCount={overview?.upcoming_events.length || 0}
        isScanning={isScanning}
        onRunScan={handleRunScan}
      />

      {toast && (
        <div
          className="fixed bottom-5 right-5 z-50 rounded-full px-4 py-2.5 text-[13px] font-semibold shadow-lg"
          style={{ backgroundColor: "var(--lime)", color: "#0a1806" }}
        >
          {toast}
        </div>
      )}

      <div className="mx-auto max-w-[1400px] px-2 pb-6 sm:px-4">
        <main className="min-h-[calc(100vh-5rem)] rounded-2xl bg-[var(--canvas)] px-4 py-6 sm:px-6 lg:px-8">
          {loading ? (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="h-[340px] animate-pulse rounded-2xl bg-[var(--surface)] lg:col-span-6" />
              <div className="h-[340px] animate-pulse rounded-2xl bg-[var(--surface)] lg:col-span-6" />
            </div>
          ) : error ? (
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-8">
              <div className="flex items-start gap-3">
                <AlertCircle className="mt-0.5 h-5 w-5 text-[var(--negative)]" />
                <div>
                  <h2 className="text-[15px] font-semibold text-[var(--ink)]">
                    API server unavailable
                  </h2>
                  <p className="mt-1 text-[13px] text-[var(--ink-secondary)]">{error}</p>
                  <button
                    type="button"
                    onClick={loadData}
                    className="mt-4 rounded-lg bg-[#0d0f12] px-4 py-2 text-[13px] font-medium text-white"
                  >
                    Retry connection
                  </button>
                </div>
              </div>
            </div>
          ) : overview ? (
            <>
              {activeTab === "overview" && (
                <KovaultOverview
                  portfolio={overview.portfolio}
                  sleeves={overview.sleeves}
                  upcomingEvents={overview.upcoming_events}
                  paperOrders={overview.paper_orders}
                  isSettling={isSettling}
                  onCheckSettlements={handleCheckSettlements}
                  onNavigate={setActiveTab}
                />
              )}

              {activeTab === "scanner" && (
                <LiveScannerView events={overview.upcoming_events} />
              )}

              {activeTab === "ledger" && (
                <PaperLedgerView
                  orders={overview.paper_orders}
                  upcomingEvents={overview.upcoming_events}
                />
              )}

              {activeTab === "history" && (
                <HistoricalTradesView
                  trades={historicalTrades}
                  historicalSummary={overview.historical_summary}
                  research={research}
                />
              )}
            </>
          ) : null}
        </main>
      </div>
    </div>
  );
}
