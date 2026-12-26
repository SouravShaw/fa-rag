import React, { useEffect, useRef, useState } from "react";
import {
  fetchCompanies,
  fetchHealth,
  fetchSavedReportById,
  fetchSavedReports,
  fetchTraces,
  streamChatTurn,
  streamReportDag,
} from "./api";
import { AuditInspector } from "./components/AuditInspector";
import { SafeMarkdown } from "./components/SafeMarkdown";
import { StructuralBreakChart } from "./components/StructuralBreakChart";
import type {
  ChatMessageItem,
  CompanyCatalogItem,
  HealthInfo,
  SavedReportSummary,
  TurnResult,
} from "./types";

type ActiveView = "chat" | "universe" | "traces";

const QUICK_PROMPTS = [
  "Explain ROCE vs ROE from Zerodha Varsity.",
  "Compare TCS and INFY ROE, ROIC, and cash conversion.",
  "What is HDFC Bank's standalone GNPA, NIM, and core P/ABV?",
  "What is Trent's EV/EBITDA reported vs pre-Ind-AS 116?",
  "What is L&T's consolidated EV/EBITDA?",
  "What did TCS management say in Q2FY27 concall Q&A?",
];

export const App: React.FC = () => {
  const [view, setView] = useState<ActiveView>("chat");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [threadId, setThreadId] = useState<string>(() => `web-${Math.random().toString(36).slice(2, 10)}`);
  const [asOfDate, setAsOfDate] = useState<string>("");
  const [input, setInput] = useState<string>("");
  const [busy, setBusy] = useState<boolean>(false);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [inspected, setInspected] = useState<TurnResult | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);

  // Universe & Reports state
  const [companies, setCompanies] = useState<CompanyCatalogItem[]>([]);
  const [companySearch, setCompanySearch] = useState<string>("");
  const [savedReports, setSavedReports] = useState<SavedReportSummary[]>([]);
  const [openedReport, setOpenedReport] = useState<SavedReportSummary | null>(null);

  // Traces state
  const [tracesData, setTracesData] = useState<{
    count: number;
    alerts: { total_traces: number; alerts: string[]; metrics: Record<string, unknown> };
    traces: Array<Record<string, unknown>>;
  } | null>(null);

  const chatBottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    if (view === "universe") {
      fetchCompanies(companySearch).then(setCompanies).catch(() => setCompanies([]));
      fetchSavedReports().then(setSavedReports).catch(() => setSavedReports([]));
    } else if (view === "traces") {
      fetchTraces().then(setTracesData).catch(() => setTracesData(null));
    }
  }, [view, companySearch]);

  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sendQuery = async (queryText: string) => {
    const trimmed = queryText.trim();
    if (!trimmed || busy) return;

    setView("chat");
    setInput("");
    setBusy(true);

    const userMsg: ChatMessageItem = {
      id: `u-${Date.now()}`,
      role: "user",
      text: trimmed,
    };
    const asstId = `a-${Date.now() + 1}`;
    const placeholder: ChatMessageItem = {
      id: asstId,
      role: "assistant",
      text: "",
      streaming: true,
      progressSteps: [],
      streamedSections: [],
      streamedSentences: [],
    };
    setMessages((prev) => [...prev, userMsg, placeholder]);

    try {
      await streamChatTurn(
        {
          query: trimmed,
          thread_id: threadId,
          as_of_date: asOfDate || undefined,
          stateless: false,
        },
        {
          onProgress: (ev) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? {
                      ...m,
                      progressSteps: [
                        ...(m.progressSteps ?? []),
                        { node: ev.node, message: ev.message, elapsed_ms: ev.elapsed_ms },
                      ],
                    }
                  : m,
              ),
            );
          },
          onSection: (sec) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? {
                      ...m,
                      streamedSections: [...(m.streamedSections ?? []), sec].sort(
                        (a, b) => a.section_no - b.section_no,
                      ),
                    }
                  : m,
              ),
            );
          },
          onSentence: (ev) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? {
                      ...m,
                      streamedSentences: [...(m.streamedSentences ?? []), ev.text],
                    }
                  : m,
              ),
            );
          },
          onComplete: (result) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? { ...m, streaming: false, text: result.final_response, result }
                  : m,
              ),
            );
            setInspected(result);
          },
          onError: (err) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === asstId ? { ...m, streaming: false, error: err } : m)),
            );
          },
        },
      );
    } catch (exc) {
      const msg = exc instanceof Error ? exc.message : String(exc);
      setMessages((prev) =>
        prev.map((m) => (m.id === asstId ? { ...m, streaming: false, error: msg } : m)),
      );
    } finally {
      setBusy(false);
    }
  };

  const launchCompanyReport = async (companyId: string) => {
    if (busy) return;
    setView("chat");
    setBusy(true);

    const userMsg: ChatMessageItem = {
      id: `u-${Date.now()}`,
      role: "user",
      text: `Analyze ${companyId} full QGLP report`,
    };
    const asstId = `a-${Date.now() + 1}`;
    const placeholder: ChatMessageItem = {
      id: asstId,
      role: "assistant",
      text: "",
      streaming: true,
      progressSteps: [],
      streamedSections: [],
      streamedSentences: [],
    };
    setMessages((prev) => [...prev, userMsg, placeholder]);

    try {
      await streamReportDag(
        { company_id: companyId, as_of_date: asOfDate || undefined },
        {
          onProgress: (ev) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? {
                      ...m,
                      progressSteps: [
                        ...(m.progressSteps ?? []),
                        { node: ev.node, message: ev.message, elapsed_ms: ev.elapsed_ms },
                      ],
                    }
                  : m,
              ),
            );
          },
          onSection: (sec) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? {
                      ...m,
                      streamedSections: [...(m.streamedSections ?? []), sec].sort(
                        (a, b) => a.section_no - b.section_no,
                      ),
                    }
                  : m,
              ),
            );
          },
          onComplete: (result) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === asstId
                  ? { ...m, streaming: false, text: result.final_response, result }
                  : m,
              ),
            );
            setInspected(result);
          },
          onError: (err) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === asstId ? { ...m, streaming: false, error: err } : m)),
            );
          },
        },
      );
    } catch (exc) {
      const msg = exc instanceof Error ? exc.message : String(exc);
      setMessages((prev) =>
        prev.map((m) => (m.id === asstId ? { ...m, streaming: false, error: msg } : m)),
      );
    } finally {
      setBusy(false);
    }
  };

  const resetThread = () => {
    setThreadId(`web-${Math.random().toString(36).slice(2, 10)}`);
    setMessages([]);
    setInspected(null);
  };

  return (
    <div className="app-shell">
      {/* Left Sidebar */}
      <nav className="sidebar">
        <div className="brand">
          <div className="brand-mark">FA</div>
          <div>
            <div className="brand-title">FA-RAG v2.6</div>
            <div className="brand-sub">Nifty 50 Equity Assistant</div>
          </div>
        </div>

        <div className="nav-group">
          <button className={view === "chat" ? "nav-btn active" : "nav-btn"} onClick={() => setView("chat")}>
            💬 Grounded Chat
          </button>
          <button
            className={view === "universe" ? "nav-btn active" : "nav-btn"}
            onClick={() => setView("universe")}
          >
            📊 Nifty 50 & Reports
          </button>
          <button
            className={view === "traces" ? "nav-btn active" : "nav-btn"}
            onClick={() => setView("traces")}
          >
            🛡️ Telemetry & Alerts
          </button>
        </div>

        <div className="pit-box">
          <label htmlFor="as-of-input">Point-in-Time (:as_of)</label>
          <input
            id="as-of-input"
            type="date"
            value={asOfDate}
            onChange={(e) => setAsOfDate(e.target.value)}
            placeholder="Latest"
          />
          <div className="pit-hint">
            Leave blank for latest PIT snapshot; pick a past date to test zero look-ahead safety.
          </div>
        </div>

        <div className="sidebar-footer">
          {health ? (
            <div className="health-card">
              <div className="health-row">
                <span className="dot-ok" /> API Online · {health.active_nifty50} Nifty 50
              </div>
              <div className="health-meta">Version: {health.data_version}</div>
              <div className="health-meta">Reranker: {health.reranker_provider}</div>
            </div>
          ) : (
            <div className="health-card">
              <div className="health-row">
                <span className="dot-warn" /> Connecting to API…
              </div>
            </div>
          )}
          <button className="secondary-btn" onClick={resetThread}>
            + New Thread
          </button>
        </div>
      </nav>

      {/* Main Content Area */}
      <main className="main-pane">
        <header className="topbar">
          <div>
            <h1>
              {view === "chat" && "Fundamental Analysis Terminal"}
              {view === "universe" && "Nifty 50 Coverage & Saved QGLP Reports"}
              {view === "traces" && "Query Traces & Automated Alert Monitor"}
            </h1>
            <span className="topbar-sub">
              Thread <code>{threadId}</code> · Zero LLM Arithmetic · Alias-Only Truth Verifier
            </span>
          </div>
          {view === "chat" && (
            <button className="secondary-btn" onClick={() => setInspectorOpen((v) => !v)}>
              {inspectorOpen ? "Hide Audit Inspector" : "Show Audit Inspector"}
            </button>
          )}
        </header>

        {view === "chat" && (
          <div className="chat-layout">
            <div className="chat-scroll">
              {messages.length === 0 && (
                <div className="welcome-card">
                  <h2>Ask any Zerodha Varsity concept or Nifty 50 fundamental question</h2>
                  <p>
                    Every financial number comes deterministically from PostgreSQL & Python Compute
                    Stage, audited by the multi-layer Truth Verifier before rendering.
                  </p>
                  <div className="preset-grid">
                    {QUICK_PROMPTS.map((q) => (
                      <button key={q} className="preset-btn" onClick={() => sendQuery(q)}>
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {messages.map((m) => (
                <div key={m.id} className={`msg-row msg-${m.role}`}>
                  <div
                    className={`msg-bubble ${m.result && inspected?.turn_no === m.result.turn_no && inspected?.thread_id === m.result.thread_id ? "selected" : ""}`}
                    onClick={() => m.result && setInspected(m.result)}
                  >
                    {m.role === "user" ? (
                      <div className="user-text">{m.text}</div>
                    ) : (
                      <>
                        {/* Provenance badges */}
                        {m.result && (
                          <div className="badge-row">
                            <span className="badge badge-lane">{m.result.lane}</span>
                            {m.result.badges.map((b) => (
                              <span key={b.id} className={`badge badge-${b.tone}`}>
                                {b.label}
                              </span>
                            ))}
                            {m.result.verification && (
                              <span
                                className={`badge ${m.result.verification.passed ? "badge-emerald" : "badge-rose"}`}
                              >
                                {m.result.verification.passed ? "✓ Verified" : "⚠ Stripped"}
                              </span>
                            )}
                            {m.result.elapsed_ms != null && (
                              <span className="latency-chip">
                                {(m.result.elapsed_ms / 1000).toFixed(2)}s
                              </span>
                            )}
                          </div>
                        )}

                        {/* Live progress indicator */}
                        {m.streaming && m.progressSteps && m.progressSteps.length > 0 && (
                          <div className="progress-bar">
                            <span className="spinner" />
                            <span>
                              {m.progressSteps[m.progressSteps.length - 1].message} (
                              {(m.progressSteps[m.progressSteps.length - 1].elapsed_ms / 1000).toFixed(1)}s)
                            </span>
                          </div>
                        )}

                        {/* Live streaming Report DAG sections */}
                        {m.streaming && m.streamedSections && m.streamedSections.length > 0 && (
                          <div className="streamed-sections">
                            {m.streamedSections.map((sec) => (
                              <div key={sec.section_id} className="section-stream-card">
                                <SafeMarkdown
                                  markdown={sec.rendered_markdown}
                                  allowedUrls={m.result?.allowed_urls ?? []}
                                />
                              </div>
                            ))}
                          </div>
                        )}

                        {/* Live streaming verified sentences */}
                        {m.streaming &&
                          (!m.streamedSections || m.streamedSections.length === 0) &&
                          m.streamedSentences &&
                          m.streamedSentences.length > 0 && (
                            <SafeMarkdown markdown={m.streamedSentences.join("\n\n")} />
                          )}

                        {/* Completed verified Markdown */}
                        {!m.streaming && m.text && (
                          <SafeMarkdown
                            markdown={m.text}
                            allowedUrls={m.result?.allowed_urls ?? []}
                          />
                        )}

                        {/* Structural-Break Charts */}
                        {m.result && m.result.charts.length > 0 && (
                          <div className="charts-grid">
                            {m.result.charts.map((ch, idx) => (
                              <StructuralBreakChart
                                key={`${ch.company_id}-${ch.metric}-${idx}`}
                                chart={ch}
                              />
                            ))}
                          </div>
                        )}

                        {/* Structured Clarify Buttons */}
                        {m.result?.clarification.pending &&
                          m.result.clarification.options.length > 0 && (
                            <div className="clarify-box">
                              <div className="clarify-label">Select an option to continue:</div>
                              <div className="clarify-buttons">
                                {m.result.clarification.options.map((opt, idx) => (
                                  <button
                                    key={idx}
                                    className="clarify-btn"
                                    disabled={busy}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      sendQuery(opt.company_id || opt.value || opt.label);
                                    }}
                                  >
                                    {opt.label}
                                  </button>
                                ))}
                              </div>
                            </div>
                          )}

                        {m.error && <div className="error-box">Error: {m.error}</div>}
                      </>
                    )}
                  </div>
                </div>
              ))}
              <div ref={chatBottomRef} />
            </div>

            <form
              className="composer"
              onSubmit={(e) => {
                e.preventDefault();
                sendQuery(input);
              }}
            >
              <input
                type="text"
                value={input}
                disabled={busy}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask a fundamental analysis question, compare peers, or type 'Analyze TCS'…"
              />
              <button type="submit" disabled={busy || !input.trim()}>
                {busy ? "Running…" : "Send"}
              </button>
            </form>
          </div>
        )}

        {view === "universe" && (
          <div className="panel-scroll">
            <div className="universe-toolbar">
              <input
                type="text"
                className="search-input"
                value={companySearch}
                onChange={(e) => setCompanySearch(e.target.value)}
                placeholder="Filter by ticker, company name, or sector…"
              />
              <span className="muted">{companies.length} companies</span>
            </div>

            {savedReports.length > 0 && (
              <div className="saved-reports-strip">
                <h3>Saved QGLP Reports ({savedReports.length})</h3>
                <div className="report-chips">
                  {savedReports.map((r) => (
                    <button
                      key={r.report_id}
                      className="report-chip"
                      onClick={() => fetchSavedReportById(r.report_id).then(setOpenedReport)}
                    >
                      <strong>{r.company_id}</strong> · {r.as_of_date}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {openedReport && (
              <div className="opened-report-card">
                <div className="opened-report-header">
                  <h3>
                    Saved Report: {openedReport.company_id} ({openedReport.as_of_date})
                  </h3>
                  <button className="secondary-btn" onClick={() => setOpenedReport(null)}>
                    Close
                  </button>
                </div>
                <SafeMarkdown
                  markdown={openedReport.final_markdown || ""}
                  allowedUrls={
                    Array.isArray((openedReport as unknown as { allowed_urls?: string[] }).allowed_urls)
                      ? ((openedReport as unknown as { allowed_urls?: string[] }).allowed_urls ?? [])
                      : []
                  }
                />
              </div>
            )}

            <div className="company-grid">
              {companies.map((c) => (
                <div key={c.company_id} className="company-card">
                  <div className="company-card-top">
                    <div>
                      <strong>{c.company_id}</strong>
                      <div className="company-name">{c.name}</div>
                    </div>
                    <span className="badge badge-lane">{c.analysis_archetype}</span>
                  </div>
                  <div className="company-meta">
                    {c.sector} · <code>{c.taxonomy_type}</code> · basis: <code>{c.default_basis}</code>
                  </div>
                  <div className="company-actions">
                    <button
                      className="primary-sm"
                      disabled={busy}
                      onClick={() => launchCompanyReport(c.company_id)}
                    >
                      Generate QGLP Report
                    </button>
                    <button
                      className="secondary-sm"
                      disabled={busy}
                      onClick={() => sendQuery(`Show ${c.company_id} key ratios and margins`)}
                    >
                      Quick Lookup
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {view === "traces" && (
          <div className="panel-scroll">
            {!tracesData ? (
              <div className="muted">Loading telemetry traces…</div>
            ) : (
              <>
                <div className="alerts-box">
                  <h3>
                    Automated Telemetry Alerts ({tracesData.alerts.alerts.length} active across{" "}
                    {tracesData.alerts.total_traces} traces)
                  </h3>
                  {tracesData.alerts.alerts.length === 0 ? (
                    <div className="ver-banner ver-pass">
                      All Spec §9.3 alert thresholds healthy (strip rate, regen rate, cache hit rate).
                    </div>
                  ) : (
                    tracesData.alerts.alerts.map((a, idx) => (
                      <div key={idx} className="ver-banner ver-fail">
                        {a}
                      </div>
                    ))
                  )}
                </div>

                <div className="md-table-wrap">
                  <table className="md-table">
                    <thead>
                      <tr>
                        <th>Trace ID</th>
                        <th>Lane</th>
                        <th>Intent</th>
                        <th>Total ms</th>
                        <th>Verified</th>
                        <th>Stripped</th>
                        <th>Cache Read</th>
                        <th>Cost ($)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {tracesData.traces.map((t, i) => (
                        <tr key={String(t.trace_id ?? i)}>
                          <td><code>{String(t.trace_id ?? "").slice(0, 12)}</code></td>
                          <td>{String(t.lane ?? "")}</td>
                          <td>{String(t.intent ?? "-")}</td>
                          <td>{String(t.total_ms ?? "-")}</td>
                          <td>{t.verifier_passed === true ? "✓" : t.verifier_passed === false ? "✗" : "-"}</td>
                          <td>{String(t.verifier_stripped_sentences ?? 0)}</td>
                          <td>{String(t.cache_read_tokens ?? 0)}</td>
                          <td>{t.token_cost_usd != null ? Number(t.token_cost_usd).toFixed(4) : "-"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        )}
      </main>

      {view === "chat" && inspectorOpen && (
        <AuditInspector result={inspected} onClose={() => setInspectorOpen(false)} />
      )}
    </div>
  );
};
