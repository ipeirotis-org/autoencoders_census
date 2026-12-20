import { useState } from "react";
import { formatCount } from "@/utils/format";

/**
 * Distribution of every row's score across the whole upload.
 *
 * The worker bins the scores (numpy histogram, 40 bins) and stores
 * { binEdges, counts, totalRows, outlierThreshold } on the job, so this
 * component only draws pre-computed bars and needs no charting library.
 *
 * Reading it: most rows score low (the tall bars on the left); the rows
 * listed on the page are the tail on the right. `outlierThreshold` is the
 * lowest score among the listed rows, marked with a dashed line and a label
 * so the split does not depend on the darker shade alone.
 *
 * Bar heights use log(count). Scores are heavily right-skewed: on a linear
 * axis the bulk is one huge bar and the tail is invisible.
 */

export interface ErrorHistogram {
  binEdges: number[];
  counts: number[];
  totalRows: number;
  outlierThreshold?: number;
}

const BAR = "#257de0";
const BAR_LISTED = "#12407a";

function formatScore(value: number): string {
  return value.toFixed(3);
}

export function ReconstructionErrorHistogram({
  histogram,
  modelType,
}: {
  histogram: ErrorHistogram;
  modelType?: string;
}) {
  const [hovered, setHovered] = useState<number | null>(null);
  const { binEdges, counts, totalRows, outlierThreshold } = histogram;

  // numpy guarantees binEdges.length === counts.length + 1; anything else is
  // a document this component should not try to draw.
  if (
    !Array.isArray(counts) ||
    !Array.isArray(binEdges) ||
    counts.length === 0 ||
    binEdges.length !== counts.length + 1
  ) {
    return null;
  }

  const scoreName =
    modelType === "chow_liu" ? "atypicality score" : "reconstruction error";
  const lowest = binEdges[0];
  const highest = binEdges[binEdges.length - 1];
  const logMax = Math.log1p(Math.max(...counts, 1));
  const hasThreshold =
    typeof outlierThreshold === "number" && Number.isFinite(outlierThreshold);
  const thresholdAt =
    hasThreshold && highest > lowest
      ? Math.min(
          100,
          Math.max(
            0,
            ((outlierThreshold! - lowest) / (highest - lowest)) * 100,
          ),
        )
      : null;
  const isListed = (index: number) =>
    hasThreshold && binEdges[index + 1] > outlierThreshold!;
  const describe = (index: number) =>
    `${formatScore(binEdges[index])} to ${formatScore(binEdges[index + 1])}: ${formatCount(counts[index])} ${counts[index] === 1 ? "row" : "rows"}`;

  return (
    <figure className="rounded-lg border border-slate-200 bg-white p-4">
      <figcaption>
        <div className="flex flex-wrap items-baseline justify-between gap-x-4">
          <h3 className="text-sm font-semibold text-slate-900">
            How the scores are spread
          </h3>
          <span className="text-xs tabular-nums text-slate-500">
            {formatCount(totalRows)} rows
          </span>
        </div>
        <p className="mt-1 text-xs leading-relaxed text-slate-600">
          Each bar counts the rows whose {scoreName} falls in that range. Most
          rows score low
          {hasThreshold
            ? `; the rows listed below are the tail from ${formatScore(outlierThreshold!)} up`
            : ""}
          . Bar heights use a log scale so that the thin tail stays visible.
        </p>
      </figcaption>

      <div className="mt-7">
        {/* The marker is positioned against the bars only, so it stops at the
            baseline instead of running through the axis labels. */}
        <div className="relative">
          {thresholdAt !== null && (
            <>
              <div
                className="pointer-events-none absolute -top-4 text-[11px] leading-none text-slate-600"
                style={
                  thresholdAt > 60
                    ? { right: `${100 - thresholdAt}%`, paddingRight: 4 }
                    : { left: `${thresholdAt}%`, paddingLeft: 4 }
                }
              >
                listed below →
              </div>
              <div
                className="pointer-events-none absolute bottom-0 top-0 z-10 border-l border-dashed border-slate-500"
                style={{ left: `${thresholdAt}%` }}
                aria-hidden
              />
            </>
          )}
          <div
            className="flex h-40 items-end gap-px border-b border-slate-300"
            role="img"
            aria-label={`Histogram of ${formatCount(totalRows)} rows by ${scoreName}, log-scaled counts. The same numbers are in the table below.`}
            onMouseLeave={() => setHovered(null)}
          >
            {counts.map((count, index) => {
              const height =
                count > 0 ? Math.max((Math.log1p(count) / logMax) * 100, 3) : 0;
              return (
                // The full-height wrapper is the hover target, so an empty or
                // very short bin can still be read.
                <div
                  key={index}
                  className="flex h-full flex-1 items-end"
                  onMouseEnter={() => setHovered(index)}
                  onMouseMove={() => setHovered(index)}
                >
                  <div
                    className="w-full rounded-t-sm"
                    style={{
                      height: `${height}%`,
                      backgroundColor: isListed(index) ? BAR_LISTED : BAR,
                      opacity: hovered === null || hovered === index ? 1 : 0.55,
                    }}
                  />
                </div>
              );
            })}
          </div>
        </div>
        <div className="mt-1 flex justify-between text-[11px] tabular-nums text-slate-500">
          <span>{formatScore(lowest)}</span>
          <span>{scoreName} →</span>
          <span>{formatScore(highest)}</span>
        </div>
      </div>

      <p
        className="mt-2 min-h-[1.25rem] text-xs tabular-nums text-slate-700"
        aria-hidden
      >
        {hovered !== null
          ? describe(hovered)
          : "Point at a bar to read its range and count."}
      </p>

      <details className="mt-1 text-xs text-slate-600">
        <summary className="cursor-pointer select-none text-blue-700 hover:underline">
          Show as a table
        </summary>
        <div className="mt-2 max-h-64 overflow-auto">
          <table className="w-full border-collapse text-left tabular-nums">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th scope="col" className="py-1 pr-4 font-medium">
                  From
                </th>
                <th scope="col" className="py-1 pr-4 font-medium">
                  To
                </th>
                <th scope="col" className="py-1 pr-4 font-medium">
                  Rows
                </th>
                {hasThreshold && (
                  <th scope="col" className="py-1 font-medium">
                    Listed below
                  </th>
                )}
              </tr>
            </thead>
            <tbody>
              {counts.map((count, index) => (
                <tr key={index} className="border-b border-slate-100">
                  <td className="py-1 pr-4">{formatScore(binEdges[index])}</td>
                  <td className="py-1 pr-4">
                    {formatScore(binEdges[index + 1])}
                  </td>
                  <td className="py-1 pr-4">{formatCount(count)}</td>
                  {hasThreshold && (
                    <td className="py-1">
                      {isListed(index) && count > 0 ? "yes" : ""}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
