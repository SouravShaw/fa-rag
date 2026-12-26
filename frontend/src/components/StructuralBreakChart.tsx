import React from "react";
import type { ChartSeries } from "../types";

interface StructuralBreakChartProps {
  chart: ChartSeries;
}

/**
 * Lightweight SVG financial chart with `structural_break`, `accounting_regime_break`,
 * and non-12M transitional fiscal period markers (Spec v2.6 §2.1 & §6.5).
 */
export const StructuralBreakChart: React.FC<StructuralBreakChartProps> = ({ chart }) => {
  const { points, regime_breaks, company_id, metric } = chart;
  if (!points || points.length === 0) return null;

  const width = 560;
  const height = 200;
  const padL = 62;
  const padR = 20;
  const padT = 26;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const values = points.map((p) => p.value);
  const minV = Math.min(0, ...values);
  const maxV = Math.max(...values, 1);
  const range = maxV - minV || 1;

  const xAt = (idx: number) =>
    points.length === 1 ? padL + plotW / 2 : padL + (idx / (points.length - 1)) * plotW;
  const yAt = (v: number) => padT + plotH - ((v - minV) / range) * plotH;
  const zeroY = yAt(0);

  const barW = Math.min(44, Math.max(14, (plotW / Math.max(points.length, 1)) * 0.52));

  const formatCompact = (v: number) => {
    const abs = Math.abs(v);
    if (abs >= 100000) return `${(v / 1000).toFixed(0)}k`;
    if (abs >= 1000) return `${(v / 1000).toFixed(1)}k`;
    return v.toFixed(0);
  };

  return (
    <div className="chart-card">
      <div className="chart-header">
        <div>
          <span className="chart-ticker">{company_id}</span>
          <span className="chart-metric">{metric.replace(/_/g, " ")}</span>
        </div>
        <span className="chart-unit">₹ Crore (PIT Audited)</span>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label={`${company_id} ${metric} trend`}>
        {/* Horizontal gridlines */}
        {[0, 0.5, 1].map((frac, i) => {
          const val = minV + frac * range;
          const y = yAt(val);
          return (
            <g key={i}>
              <line x1={padL} x2={width - padR} y1={y} y2={y} stroke="#1f2a3d" strokeDasharray="3 3" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#8ea0bc">
                {formatCompact(val)}
              </text>
            </g>
          );
        })}

        {/* Zero baseline */}
        <line x1={padL} x2={width - padR} y1={zeroY} y2={zeroY} stroke="#334155" />

        {/* Bars */}
        {points.map((pt, idx) => {
          const cx = xAt(idx);
          const yVal = yAt(pt.value);
          const barTop = Math.min(yVal, zeroY);
          const barH = Math.max(2, Math.abs(zeroY - yVal));
          const isTransitional = pt.period_months != null && pt.period_months !== 12 && pt.period_months !== 3 && pt.period_months !== 6;
          return (
            <g key={`${pt.period}-${idx}`}>
              <rect
                x={cx - barW / 2}
                y={barTop}
                width={barW}
                height={barH}
                rx={4}
                fill={pt.value < 0 ? "#ef4444" : isTransitional ? "#f59e0b" : "#38bdf8"}
                opacity={0.88}
              />
              <text x={cx} y={barTop - 5} textAnchor="middle" fontSize="10" fill="#dbeafe">
                {formatCompact(pt.value)}
              </text>
              <text x={cx} y={height - 14} textAnchor="middle" fontSize="10" fill="#94a3b8">
                {pt.period}
                {isTransitional ? ` (${pt.period_months}M)` : ""}
              </text>
            </g>
          );
        })}

        {/* Structural / Accounting Regime Break vertical markers anchored to `period_end` ([LOW-01]) */}
        {regime_breaks.map((brk, bIdx) => {
          const brkMs = Date.parse(brk.date);
          const ptTimes = points.map((p) => (p.period_end ? Date.parse(p.period_end) : Number.NaN));
          let xPos = padL + ((bIdx + 1) / (regime_breaks.length + 1)) * plotW;
          if (!Number.isNaN(brkMs) && ptTimes.every((t) => !Number.isNaN(t)) && points.length >= 2) {
            if (brkMs <= ptTimes[0]) {
              xPos = padL;
            } else if (brkMs >= ptTimes[ptTimes.length - 1]) {
              xPos = padL + plotW;
            } else {
              for (let i = 0; i < ptTimes.length - 1; i++) {
                if (brkMs >= ptTimes[i] && brkMs <= ptTimes[i + 1]) {
                  const span = ptTimes[i + 1] - ptTimes[i] || 1;
                  const frac = (brkMs - ptTimes[i]) / span;
                  xPos = xAt(i) + frac * (xAt(i + 1) - xAt(i));
                  break;
                }
              }
            }
          }
          return (
            <g key={`${brk.date}-${bIdx}`}>
              <line
                x1={xPos}
                x2={xPos}
                y1={padT - 8}
                y2={height - padB}
                stroke="#f97316"
                strokeWidth="1.5"
                strokeDasharray="4 3"
              />
              <circle cx={xPos} cy={padT - 8} r={3.5} fill="#f97316" />
            </g>
          );
        })}
      </svg>

      {regime_breaks.length > 0 && (
        <div className="chart-breaks">
          {regime_breaks.map((brk, i) => (
            <span key={i} className="break-pill">
              ⚡ {brk.category.replace(/_/g, " ")} ({brk.date}): {brk.title}
            </span>
          ))}
        </div>
      )}
    </div>
  );
};
