import { useState } from "react";
import { formatCount, formatShare } from "@/utils/format";

interface Decile {
  decile: number;
  respondents: number;
  rate: number | null;
}

interface DecileChartProps {
  deciles: Decile[];
  /** Share flagged by the reference check across everyone (0..1). */
  baseRate: number;
  /** What the reference check flags, e.g. "failed the attention check". */
  flaggedPhrase: string;
}

// Plot geometry (SVG user units; the SVG scales with its container).
const WIDTH = 640;
const HEIGHT = 240;
const MARGIN = { top: 18, right: 16, bottom: 46, left: 44 };
const PLOT_W = WIDTH - MARGIN.left - MARGIN.right;
const PLOT_H = HEIGHT - MARGIN.top - MARGIN.bottom;
const BAR_W = 24;
const RADIUS = 4;

const SERIES = "#257de0";
const TEXT_SECONDARY = "#64748b";
const GRID = "#e2e8f0";

/** A "nice" axis maximum at or above `value` (shares, 0..1). */
function niceMax(value: number): number {
  const steps = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1];
  return steps.find((step) => step >= value) ?? 1;
}

/** Column with a rounded data end and a square baseline. */
function columnPath(x: number, y: number, width: number, height: number): string {
  const r = Math.min(RADIUS, height, width / 2);
  return [
    `M${x},${y + height}`,
    `V${y + r}`,
    `Q${x},${y} ${x + r},${y}`,
    `H${x + width - r}`,
    `Q${x + width},${y} ${x + width},${y + r}`,
    `V${y + height}`,
    "Z",
  ].join(" ");
}

/**
 * Share of respondents flagged by the survey's own check, by decile of
 * atypicality (1 = the 10% of rows the model found least typical).
 *
 * If the scores carried no information about the check, every column would
 * sit on the dashed line. One series, so one hue and no legend; the dashed
 * reference line is labeled with its name and value; each column has a
 * hover / keyboard tooltip and the same numbers are available as a table.
 */
export function DecileChart({ deciles, baseRate, flaggedPhrase }: DecileChartProps) {
  const [active, setActive] = useState<number | null>(null);
  const rates = deciles.map((d) => d.rate ?? 0);
  const yMax = niceMax(Math.max(...rates, baseRate) * 1.08);
  const band = PLOT_W / deciles.length;
  const y = (value: number) => MARGIN.top + PLOT_H - (value / yMax) * PLOT_H;
  const ticks = [0, yMax / 2, yMax];
  const baseY = y(baseRate);
  const activeDecile = active === null ? null : deciles[active];

  return (
    <figure className="m-0">
      <div className="relative">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="block h-auto w-full"
          role="img"
          aria-label={`Share of respondents who ${flaggedPhrase}, by decile of atypicality. Overall share ${formatShare(baseRate)}.`}
        >
          {/* Recessive horizontal grid and y labels */}
          {ticks.map((tick) => (
            <g key={tick}>
              <line x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} strokeWidth={1} />
              <text x={MARGIN.left - 8} y={y(tick)} textAnchor="end" dominantBaseline="middle" fontSize={11} fill={TEXT_SECONDARY}>
                {formatShare(tick) || "0%"}
              </text>
            </g>
          ))}

          {/* Columns */}
          {deciles.map((d, index) => {
            const value = d.rate ?? 0;
            const x = MARGIN.left + index * band + (band - BAR_W) / 2;
            const top = y(value);
            const height = MARGIN.top + PLOT_H - top;
            return (
              <g key={d.decile}>
                {height > 0 && <path d={columnPath(x, top, BAR_W, height)} fill={SERIES} opacity={active === null || active === index ? 1 : 0.55} />}
                <text x={x + BAR_W / 2} y={HEIGHT - MARGIN.bottom + 16} textAnchor="middle" fontSize={11} fill={TEXT_SECONDARY}>
                  {d.decile}
                </text>
                {/* Direct label on the first column only: the headline value. */}
                {index === 0 && (
                  <text x={x + BAR_W / 2} y={top - 6} textAnchor="middle" fontSize={11} fontWeight={600} fill="#0f172a">
                    {formatShare(value)}
                  </text>
                )}
              </g>
            );
          })}

          {/* Reference line: the overall share, over the columns */}
          <line
            x1={MARGIN.left}
            x2={WIDTH - MARGIN.right}
            y1={baseY}
            y2={baseY}
            stroke={TEXT_SECONDARY}
            strokeWidth={1.5}
            strokeDasharray="6 4"
          />
          <text
            x={WIDTH - MARGIN.right}
            y={baseY - 6}
            textAnchor="end"
            fontSize={11}
            fill={TEXT_SECONDARY}
            stroke="#ffffff"
            strokeWidth={3}
            paintOrder="stroke"
          >
            All respondents: {formatShare(baseRate)}
          </text>

          {/* Axis title */}
          <text x={MARGIN.left} y={HEIGHT - 8} fontSize={11} fill={TEXT_SECONDARY}>
            1 = least typical 10% of rows
          </text>
          <text x={WIDTH - MARGIN.right} y={HEIGHT - 8} textAnchor="end" fontSize={11} fill={TEXT_SECONDARY}>
            10 = most typical 10%
          </text>

          {/* Hit targets: the whole band, taller than the mark */}
          {deciles.map((d, index) => (
            <rect
              key={d.decile}
              x={MARGIN.left + index * band}
              y={MARGIN.top}
              width={band}
              height={PLOT_H}
              fill="transparent"
              tabIndex={0}
              role="img"
              aria-label={`Decile ${d.decile}: ${formatShare(d.rate ?? 0)} of ${formatCount(d.respondents)} respondents ${flaggedPhrase}`}
              onMouseEnter={() => setActive(index)}
              // Also on move: when the chart renders under a pointer that is
              // already resting there (arriving from a sample card), no
              // enter event fires until the pointer leaves and comes back.
              onMouseMove={() => setActive(index)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(index)}
              onBlur={() => setActive(null)}
              style={{ outline: "none" }}
            />
          ))}
        </svg>

        {activeDecile && active !== null && (
          <div
            className="pointer-events-none absolute top-0 z-10 w-44 -translate-x-1/2 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs shadow-md"
            style={{ left: `${((MARGIN.left + (active + 0.5) * band) / WIDTH) * 100}%` }}
            role="tooltip"
          >
            <p className="font-semibold text-slate-900">Decile {activeDecile.decile}</p>
            <p className="text-slate-600">
              {formatShare(activeDecile.rate ?? 0)} of {formatCount(activeDecile.respondents)} respondents{" "}
              {flaggedPhrase}
            </p>
          </div>
        )}
      </div>

      <details className="mt-2 text-xs text-slate-600">
        <summary className="cursor-pointer select-none text-blue-700 hover:underline">Show these numbers as a table</summary>
        <table className="mt-2 w-full max-w-sm border-collapse text-left tabular-nums">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-1 pr-3 font-medium">Decile</th>
              <th className="py-1 pr-3 font-medium">Respondents</th>
              <th className="py-1 font-medium">Share flagged</th>
            </tr>
          </thead>
          <tbody>
            {deciles.map((d) => (
              <tr key={d.decile} className="border-b border-slate-100">
                <td className="py-1 pr-3">{d.decile}</td>
                <td className="py-1 pr-3">{formatCount(d.respondents)}</td>
                <td className="py-1">{formatShare(d.rate ?? 0) || "0%"}</td>
              </tr>
            ))}
            <tr>
              <td className="py-1 pr-3 font-medium">All</td>
              <td className="py-1 pr-3">{formatCount(deciles.reduce((sum, d) => sum + d.respondents, 0))}</td>
              <td className="py-1">{formatShare(baseRate)}</td>
            </tr>
          </tbody>
        </table>
      </details>
    </figure>
  );
}
