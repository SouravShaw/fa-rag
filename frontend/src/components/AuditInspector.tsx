import React, { useState } from "react";
import type { TurnResult } from "../types";

interface AuditInspectorProps {
  result: TurnResult | null;
  onClose: () => void;
}

type InspectorTab = "facts" | "deltas" | "passages" | "seams" | "telemetry";

export const AuditInspector: React.FC<AuditInspectorProps> = ({ result, onClose }) => {
  const [tab, setTab] = useState<InspectorTab>("facts");

  if (!result) {
    return (
      <aside className="inspector-drawer">
        <div className="inspector-header">
          <h3>Audit Inspector</h3>
          <button className="icon-btn" onClick={onClose} aria-label="Close Inspector">
            ✕
          </button>
        </div>
        <div className="inspector-empty">
          Select any assistant response to inspect verified SQL facts, signed deltas, retrieved
          passages, methodology seams, and node telemetry.
        </div>
      </aside>
    );
  }

  const { audit, verification } = result;

  return (
    <aside className="inspector-drawer">
      <div className="inspector-header">
        <div>
          <h3>Audit Inspector</h3>
          <div className="inspector-sub">
            Lane: <code>{result.lane}</code> · As-of: <code>{result.as_of_date}</code> · Ver:{" "}
            <code>{result.data_version}</code>
          </div>
        </div>
        <button className="icon-btn" onClick={onClose} aria-label="Close Inspector">
          ✕
        </button>
      </div>

      {verification && (
        <div className={`ver-banner ${verification.passed ? "ver-pass" : "ver-fail"}`}>
          <span>
            Truth Verifier: <strong>{verification.passed ? "PASSED" : "FLAGGED"}</strong>
          </span>
          <span>
            stripped={verification.stripped_count} · regen={verification.verifier_regen_count} ·
            nli={verification.causal_nli_flags}
          </span>
        </div>
      )}

      <div className="inspector-tabs">
        <button className={tab === "facts" ? "active" : ""} onClick={() => setTab("facts")}>
          Facts ({audit.facts.length})
        </button>
        <button className={tab === "deltas" ? "active" : ""} onClick={() => setTab("deltas")}>
          Deltas ({audit.deltas.length})
        </button>
        <button className={tab === "passages" ? "active" : ""} onClick={() => setTab("passages")}>
          Sources ({audit.passages.length})
        </button>
        <button className={tab === "seams" ? "active" : ""} onClick={() => setTab("seams")}>
          Seams ({audit.blocked_notices.length + audit.methodology_warnings.length})
        </button>
        <button className={tab === "telemetry" ? "active" : ""} onClick={() => setTab("telemetry")}>
          Telemetry
        </button>
      </div>

      <div className="inspector-body">
        {tab === "facts" && (
          <div className="audit-list">
            {audit.facts.length === 0 ? (
              <div className="muted">No SQL or computed numeric facts on this turn.</div>
            ) : (
              audit.facts.map((f, i) => (
                <div key={`${f.alias}-${i}`} className="audit-card">
                  <div className="audit-card-top">
                    <code className="alias-chip">{f.alias}</code>
                    <strong>{f.formatted}</strong>
                  </div>
                  <div className="audit-meta">
                    {f.company_id} · {f.metric} · {f.period} ({f.basis})
                  </div>
                  {f.status_tag && <span className="status-tag">{f.status_tag}</span>}
                  {f.source_doc_id && (
                    <div className="audit-sub">
                      Doc: <code>{f.source_doc_id}</code>
                      {f.available_from ? ` · PIT ${f.available_from}` : ""}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        )}

        {tab === "deltas" && (
          <div className="audit-list">
            {audit.deltas.length === 0 ? (
              <div className="muted">No signed deltas emitted on this turn.</div>
            ) : (
              audit.deltas.map((d, i) => (
                <div key={`${d.alias}-${i}`} className="audit-card">
                  <div className="audit-card-top">
                    <code className="alias-chip">{d.alias}</code>
                    <span className={`dir-badge dir-${d.direction}`}>
                      {d.direction.toUpperCase()} {d.formatted}
                    </span>
                  </div>
                  <div className="audit-meta">{d.label}</div>
                  {d.comparison_basis && (
                    <div className="audit-sub">Basis: {d.comparison_basis}</div>
                  )}
                </div>
              ))
            )}
          </div>
        )}

        {tab === "passages" && (
          <div className="audit-list">
            {audit.passages.length === 0 ? (
              <div className="muted">No retrieved narrative passages on this turn.</div>
            ) : (
              audit.passages.map((p, i) => (
                <div key={`${p.chunk_id}-${i}`} className="audit-card">
                  <div className="audit-card-top">
                    <span className="origin-chip">{p.text_origin}</span>
                    {p.rerank_score != null && (
                      <span className="score-chip">score {p.rerank_score.toFixed(2)}</span>
                    )}
                  </div>
                  <div className="audit-meta">
                    {p.title || p.doc_id}
                    {p.page_start ? ` · p.${p.page_start}` : ""}
                    {p.chapter_no ? ` · Ch.${p.chapter_no}` : ""}
                  </div>
                  <p className="audit-excerpt">{p.excerpt}</p>
                  <div className="audit-sub">
                    <code>{p.chunk_id}</code> · {p.source_name}
                  </div>
                </div>
              ))
            )}
          </div>
        )}

        {tab === "seams" && (
          <div className="audit-list">
            {audit.blocked_notices.map((n, i) => (
              <div key={`blk-${i}`} className="audit-card warn-card">
                <strong>Archetype Guardrail</strong>
                <p>{n}</p>
              </div>
            ))}
            {audit.methodology_warnings.map((w, i) => (
              <div key={`warn-${i}`} className="audit-card seam-card">
                <strong>Methodology / Regulatory Seam</strong>
                <p>{w}</p>
              </div>
            ))}
            {Object.keys(audit.coverage_gaps).length > 0 && (
              <div className="audit-card">
                <strong>Coverage Gaps</strong>
                <pre className="json-mini">{JSON.stringify(audit.coverage_gaps, null, 2)}</pre>
              </div>
            )}
            {audit.blocked_notices.length === 0 &&
              audit.methodology_warnings.length === 0 &&
              Object.keys(audit.coverage_gaps).length === 0 && (
                <div className="muted">No blocked metrics or methodology seams triggered.</div>
              )}
          </div>
        )}

        {tab === "telemetry" && (
          <div className="audit-list">
            <div className="audit-card">
              <strong>Node Timings (ms)</strong>
              <pre className="json-mini">{JSON.stringify(audit.node_timings, null, 2)}</pre>
            </div>
            <div className="audit-card">
              <strong>Tool Calls ({audit.tool_calls.length})</strong>
              <pre className="json-mini">{JSON.stringify(audit.tool_calls, null, 2)}</pre>
            </div>
            <div className="audit-card">
              <strong>Usage & Cache Telemetry</strong>
              <pre className="json-mini">{JSON.stringify(audit.usage_telemetry, null, 2)}</pre>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
