"use client";

import { useCallback, useEffect, useState } from "react";
import { StrategyName } from "../components/StrategyName";
import { TopNav, type ActiveTab } from "../components/TopNav";
import { AccountDesk } from "../components/AccountDesk";
import { AccountScanner, AccountLedger, Archive } from "../components/AccountRecords";
import { labels, latestDecisions, strategies, timestamp, type PaperReport, type Strategy } from "../lib/paperAccounts";
import { StudyPanel, type Study } from "../components/StudyPanel";
import { ReadingGuide } from "../components/ReadingGuide";


export default function DashboardPage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("overview");
  const [strategy, setStrategy] = useState<Strategy>("A2");
  const [ticker,setTicker] = useState("");
  const [study, setStudy] = useState<Study>("tearsheets");
  const [report, setReport] = useState<PaperReport | null>(null);
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const [archive, setArchive] = useState(false);
  const running = report?.scan_status.state === "running";

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const res = await fetch("/api/prospective", { cache: "no-store", signal });
      const data = await res.json().catch(() => { throw new Error("Cannot reach the paper account service."); });
      if (!res.ok) throw new Error(data.error || "Account report unavailable.");
      if (!data.paper_only || strategies.some(key => !data.accounts?.[key])) {
        throw new Error("Incomplete paper report. Check that the scanner supports all four accounts.");
      }
      if (!signal?.aborted) {
        setReport(data);
        setError("");
      }
    } catch (e) {
      if (!signal?.aborted) setError(e instanceof Error ? e.message : "Cannot load the paper accounts.");
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      if (!document.hidden) await refresh(controller.signal);
      if (!controller.signal.aborted) timer = setTimeout(poll, running ? 2000 : 30000);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [refresh, running]);

  const handleRunScan = async () => {
    if (running || starting || !report || error) return;
    setStarting(true);
    try {
      const response = await fetch("/api/prospective/scan", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
      });
      if (!response.ok) {
        const failure = await response.json();
        throw new Error(failure.error || "The paper scan could not start.");
      }
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Scan interrupted. Refresh the account status.");
    } finally {
      setStarting(false);
    }
  };

  useEffect(() => {
    function restore() {
      const [view, id = ""] = window.location.hash.slice(1).split("/");
      const tab = view === "scanner" || view === "history" || view === "ledger" ? view : "overview";
      setActiveTab(tab);
      setTicker(id);
      setArchive(false);
    }
    restore();
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, []);

  const expand = (id:string) => {
    window.history.replaceState(null,"","#"+activeTab+(id?"/"+id:""));
    setTicker(id);
  };

  const navigate = (tab: ActiveTab, position = "") => {
    const hash = "#"+tab+(position?"/"+position:"");
    if (window.location.hash!==hash) window.history.pushState(null,"",hash);
    setTicker(position);
    setActiveTab(tab);
    setArchive(false);
    window.scrollTo(0, 0);
  };
  const snapshot = report?.last_scan?.ts;
  const decisions = report ? latestDecisions(report, strategy) : [];
  const trades = report?.trades.filter(t => t.strategy === strategy) ?? [];
  return (
    <div className="desk-frame bg-[var(--chrome)] text-[var(--ink)]">
      <TopNav
        activeTab={activeTab}
        onTabChange={navigate}
        lastScannedAt={snapshot ? new Date(snapshot * 1000).toISOString() : null}
        openOrdersCount={report?.accounts[strategy].open_trades ?? 0}
        upcomingCount={decisions.length}
        isScanning={starting || running}
        scanUnavailable={!report || Boolean(error) || archive || activeTab === "history"}
        onRunScan={handleRunScan}
      />

      <div className="mx-auto max-w-[1400px] px-2 pb-6 sm:px-4">
        <main className="min-h-[calc(100vh-8rem)] rounded-lg bg-[var(--canvas)] p-3 sm:p-5 lg:p-6">
          {activeTab === "history" ? (
            <StudyPanel selected={study} onChange={setStudy} />
          ) : (
            <>
              {activeTab !== "overview" && <div className="record-head">
                <h1>{activeTab==="scanner"?"Markets":archive?"Archive":"Positions"}</h1>
                <div className="account-tabs" role="group" aria-label="Paper account">
                  {strategies.map(s=><button key={s} data-strategy={s} aria-pressed={!archive && strategy===s}
                    onClick={()=>{setStrategy(s);setArchive(false)}}><StrategyName id={s}>{labels[s]}</StrategyName></button>)}
                  {activeTab==="ledger" && <button aria-pressed={archive} onClick={()=>setArchive(true)}>Archive</button>}
                </div>
              </div>}
              {activeTab === "ledger" && archive ? <Archive /> : (
                <>
                  {error && <div role="alert" className="my-4 text-sm text-[var(--negative)]">
                    {report && "Showing the last saved report. "}{error}{" "}
                    <button type="button" className="underline" onClick={() => void refresh()}>Refresh report</button>
                  </div>}
                  {!report && !error && <p role="status">Loading paper accounts…</p>}
                  {report && <>
                    <div className="text-xs text-[var(--ink-secondary)] [&:not(:empty)]:mb-3" role="status">
                      {running || starting ? "Scanning… " : ""}
                      {activeTab !== "overview" && !report.accounts[strategy].history.length && "Awaiting this account’s first scan."}
                      {report.last_scan?.meta?.warnings?.map(warning => (
                        <p key={warning} className="mt-2 text-[var(--negative)]">{warning}</p>
                      ))}
                      {report.scan_status.state === "error" && <p className="mt-2 text-[var(--negative)]">
                        The last attempt failed. {report.scan_status.error} Earlier results may be stale.
                      </p>}
                    </div>
                    {activeTab === "overview" && <AccountDesk report={report} strategy={strategy}
                      trades={trades} select={setStrategy} navigate={navigate} />}
                    {activeTab === "scanner" && <AccountScanner selected={ticker} select={expand} openTrade={id=>navigate("ledger",id)}
                      report={report} decisions={decisions} trades={trades} />}
                    {activeTab === "ledger" && <AccountLedger selected={ticker} select={expand} strategy={strategy} trades={trades} report={report} />}
                  </>}
                  {activeTab !== "overview" && report && <div className="record-footer"><span>Updated {timestamp(snapshot ?? null)}</span><ReadingGuide key={activeTab} tab={activeTab}/></div>}
                </>
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
