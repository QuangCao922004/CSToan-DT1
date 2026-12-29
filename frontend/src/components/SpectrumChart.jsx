import React from "react";

export default function SpectrumChart({
  singularValues = [],
  cumulativeEnergy = null,
  selectedK = null,
  thresholdValue = null,
  title = "Phổ trị kỳ dị (Singular Values)",
}) {
  if (!singularValues.length) return null;

  const w = 560;
  const h = 210;
  const padL = 48;
  const padR = cumulativeEnergy ? 44 : 18;
  const padT = 18;
  const padB = 32;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const n = singularValues.length;
  const maxS = Math.max(...singularValues, 1e-9);
  const logMax = Math.log10(maxS + 1);

  const xPos = (i) => padL + (n > 1 ? (i / (n - 1)) * plotW : 0);
  const yPosS = (val) => padT + plotH - (Math.log10(Math.max(val, 0) + 1) / Math.max(logMax, 1e-9)) * plotH;
  const yPosE = (e) => padT + plotH - Math.min(1, Math.max(0, e)) * plotH;

  const sPath = singularValues
    .map((val, i) => `${i === 0 ? "M" : "L"} ${xPos(i).toFixed(1)} ${yPosS(val).toFixed(1)}`)
    .join(" ");

  const ePath = cumulativeEnergy
    ? cumulativeEnergy
        .map((val, i) => `${i === 0 ? "M" : "L"} ${xPos(i).toFixed(1)} ${yPosE(val).toFixed(1)}`)
        .join(" ")
    : null;

  const kIndex = selectedK ? Math.min(n - 1, Math.max(0, selectedK - 1)) : null;

  return (
    <div className="chart-card">
      <div className="chart-header">
        <span>{title}</span>
        <span className="chart-legend">
          <i className="dot dot-blue" /> log10(σᵢ + 1)
          {ePath && (
            <>
              <i className="dot dot-emerald" style={{ marginLeft: 10 }} /> Năng lượng tích lũy
            </>
          )}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="spectrum-svg">
        {/* Horizontal grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          return (
            <line
              key={frac}
              x1={padL}
              y1={y}
              x2={w - padR}
              y2={y}
              stroke="#263248"
              strokeDasharray="3 3"
            />
          );
        })}

        {/* Threshold line (for denoising) */}
        {thresholdValue !== null && thresholdValue > 0 && (
          <>
            <line
              x1={padL}
              y1={yPosS(thresholdValue)}
              x2={w - padR}
              y2={yPosS(thresholdValue)}
              stroke="#f59e0b"
              strokeWidth="1.5"
              strokeDasharray="5 4"
            />
            <text
              x={w - padR - 4}
              y={Math.max(padT + 12, yPosS(thresholdValue) - 5)}
              textAnchor="end"
              fill="#fbbf24"
              fontSize="11"
            >
              τ = {thresholdValue.toFixed(1)}
            </text>
          </>
        )}

        {/* Selected k vertical marker */}
        {kIndex !== null && (
          <>
            <line
              x1={xPos(kIndex)}
              y1={padT}
              x2={xPos(kIndex)}
              y2={padT + plotH}
              stroke="#f43f5e"
              strokeWidth="1.5"
              strokeDasharray="4 3"
            />
            <text
              x={Math.min(w - padR - 24, xPos(kIndex) + 5)}
              y={padT + 13}
              fill="#fb7185"
              fontSize="11"
              fontWeight="600"
            >
              k = {selectedK}
            </text>
          </>
        )}

        {/* Curves */}
        <path d={sPath} fill="none" stroke="#38bdf8" strokeWidth="2.2" />
        {ePath && <path d={ePath} fill="none" stroke="#34d399" strokeWidth="2" />}

        {/* Axes labels */}
        <text x={padL} y={h - 8} fill="#94a3b8" fontSize="11">
          1
        </text>
        <text x={padL + plotW / 2} y={h - 8} textAnchor="middle" fill="#94a3b8" fontSize="11">
          Chỉ số trị kỳ dị (i)
        </text>
        <text x={w - padR} y={h - 8} textAnchor="end" fill="#94a3b8" fontSize="11">
          {n}
        </text>

        <text x={padL - 6} y={padT + 4} textAnchor="end" fill="#94a3b8" fontSize="10">
          {maxS.toFixed(0)}
        </text>
        <text x={padL - 6} y={padT + plotH} textAnchor="end" fill="#94a3b8" fontSize="10">
          0
        </text>

        {ePath && (
          <>
            <text x={w - padR + 6} y={padT + 4} fill="#34d399" fontSize="10">
              100%
            </text>
            <text x={w - padR + 6} y={padT + plotH} fill="#34d399" fontSize="10">
              0%
            </text>
          </>
        )}
      </svg>
    </div>
  );
}
