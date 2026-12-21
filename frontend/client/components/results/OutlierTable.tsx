import { useMemo, useState } from "react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { ChevronDown, ChevronRight } from "lucide-react";
import { ContributionScores, type Contribution } from "./ContributionScores";

/**
 * One flagged row.
 *
 * Records written by worker.py keep the uploaded columns under `data` and
 * system fields at the top level, so no system key can collide with a
 * user's column name. The pre-processed samples use the same shape, minus
 * `data`, plus a rank, the source row number and whether the survey's own
 * check flagged the respondent.
 */
export interface OutlierRecord {
  data?: Record<string, unknown>;
  reconstruction_error: number;
  contributions?: Contribution[];
  /** 1-based data row in the uploaded file, when the worker recorded it. */
  row?: number;
  rank?: number;
  /** Samples only: flagged by the survey's own reference check. */
  flagged_by_check?: boolean;
  /** Additional review cues, separate from the score and its contributions. */
  straightlined?: boolean;
  auto_rpr?: number | null;
  response_seconds?: number | null;
  time_percentile?: number | null;
}

interface OutlierTableProps {
  outliers: OutlierRecord[];
  modelType?: string;
  title?: string;
  /** Rows expanded on first render, counted from the top. */
  initiallyOpen?: number;
  /** Label for `flagged_by_check`, e.g. "Failed attention check". */
  checkLabel?: string;
}

const PAGE_SIZE = 25;

/** Answer shown next to a column name. Never renders objects. */
function displayValue(value: unknown): string | undefined {
  if (value === null || value === undefined) return undefined;
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return undefined;
}

/**
 * The uploaded columns of a record.
 *
 * The Vertex autoencoder path (train/task.py) still writes flat records:
 * the user's columns sit at the top level next to `reconstruction_error`,
 * with no `data` object and no contributions. Those are read as the row
 * itself, so such a job still shows its answers.
 */
function rowData(outlier: OutlierRecord): Record<string, unknown> {
  if (outlier.data && typeof outlier.data === "object") return outlier.data;
  if (outlier.contributions) return {};
  return outlier as unknown as Record<string, unknown>;
}

function withValues(outlier: OutlierRecord): Contribution[] {
  const data = rowData(outlier);
  return (outlier.contributions ?? []).map((item) => ({
    ...item,
    value: item.value ?? displayValue(data[item.column]),
  }));
}

function ReviewCues({ outlier }: { outlier: OutlierRecord }) {
  // A flat legacy record can have user-supplied columns with these names.
  if (!outlier.data && !outlier.contributions) return null;
  const { straightlined, auto_rpr, response_seconds, time_percentile } = outlier;
  const hasTime = Number.isFinite(response_seconds) && response_seconds > 0;
  const hasReliability = Number.isFinite(auto_rpr);
  if (straightlined !== true && !hasTime && !hasReliability) return null;

  return (
    <span className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums text-slate-600">
      <span className="sr-only">Additional review cues</span>
      {straightlined === true && (
        <span className="rounded bg-amber-50 px-1.5 py-0.5 font-medium text-amber-900">
          Straightlining
        </span>
      )}
      {hasReliability && <span>Auto-RPR {auto_rpr.toFixed(2)}</span>}
      {hasTime && (
        <span>
          Time {response_seconds.toLocaleString()} s
          {Number.isFinite(time_percentile) && (
            <> (percentile {time_percentile.toLocaleString(undefined, { maximumFractionDigits: 1 })})</>
          )}
        </span>
      )}
    </span>
  );
}

/**
 * The ranked list of rows that fit the rest of the data least.
 *
 * Collapsed, a row shows its rank, where it is in the file, its score and
 * the two answers that contributed most, so the list can be scanned
 * without opening anything. Expanded, it shows every contributing answer
 * and (for uploads) the full row.
 */
export function OutlierTable({
  outliers,
  modelType,
  title = "Rows that fit the rest of the data least",
  initiallyOpen = 1,
  checkLabel,
}: OutlierTableProps) {
  const [visible, setVisible] = useState(PAGE_SIZE);
  const shown = outliers.slice(0, visible);
  const scoreLabel = modelType === "chow_liu" ? "Atypicality score" : "Reconstruction error";

  return (
    <section className="overflow-hidden rounded-lg border border-slate-200 bg-white">
      <header className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-b border-slate-200 bg-slate-50 px-4 py-2.5">
        <h3 className="text-sm font-semibold text-slate-900">
          {title} <span className="font-normal text-slate-500">({outliers.length})</span>
        </h3>
        <p className="text-xs text-slate-500">
          {scoreLabel}: higher means the row is harder to predict from the rest
        </p>
      </header>
      <ol className="divide-y divide-slate-200">
        {shown.map((outlier, index) => (
          <OutlierRow
            key={outlier.rank ?? index}
            position={outlier.rank ?? index + 1}
            outlier={outlier}
            defaultOpen={index < initiallyOpen}
            checkLabel={checkLabel}
          />
        ))}
      </ol>
      {outliers.length > visible && (
        <div className="border-t border-slate-200 px-4 py-3 text-center">
          <button
            type="button"
            className="text-sm font-medium text-blue-700 hover:underline"
            onClick={() => setVisible((count) => count + PAGE_SIZE)}
          >
            Show {Math.min(PAGE_SIZE, outliers.length - visible)} more
          </button>
        </div>
      )}
    </section>
  );
}

function OutlierRow({
  outlier,
  position,
  defaultOpen,
  checkLabel,
}: {
  outlier: OutlierRecord;
  position: number;
  defaultOpen: boolean;
  checkLabel?: string;
}) {
  const [isOpen, setIsOpen] = useState(defaultOpen);
  const contributions = useMemo(() => withValues(outlier), [outlier]);
  // With nothing to explain the score, the row itself is all there is to show.
  const [showRow, setShowRow] = useState(contributions.length === 0);
  // Flat legacy records have no system fields besides the score, so a
  // top-level `row` there would be one of the user's own columns.
  const rowNumber =
    (outlier.data || outlier.contributions) && typeof outlier.row === "number"
      ? outlier.row
      : undefined;

  const score =
    typeof outlier.reconstruction_error === "number"
      ? outlier.reconstruction_error.toFixed(3)
      : "—";
  const rowEntries = useMemo(
    () =>
      Object.entries(rowData(outlier)).filter(
        ([key, value]) => key !== "reconstruction_error" && displayValue(value) !== undefined,
      ),
    [outlier],
  );
  const headline = contributions.slice(0, 2);

  return (
    <li>
      <Collapsible open={isOpen} onOpenChange={setIsOpen}>
        <CollapsibleTrigger asChild>
          <button
            type="button"
            className="flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-blue-500"
          >
            {isOpen ? (
              <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" aria-hidden />
            ) : (
              <ChevronRight className="h-4 w-4 shrink-0 text-slate-400" aria-hidden />
            )}
            <span className="w-9 shrink-0 text-sm font-semibold tabular-nums text-slate-900">
              #{position}
            </span>
            <span className="min-w-0 flex-1">
              <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                {rowNumber !== undefined && (
                  <span className="text-sm text-slate-700">Row {rowNumber.toLocaleString()}</span>
                )}
                {outlier.flagged_by_check === true && checkLabel && (
                  <span className="rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-900">
                    {checkLabel}
                  </span>
                )}
              </span>
              {headline.length > 0 && (
                <span className="mt-0.5 block truncate text-xs text-slate-500">
                  {headline
                    .map((item) => (item.value !== undefined ? `${item.column}: ${item.value}` : item.column))
                    .join("  ·  ")}
                </span>
              )}
              <ReviewCues outlier={outlier} />
            </span>
            <span className="shrink-0 text-sm tabular-nums text-slate-700" title="Score">
              {score}
            </span>
          </button>
        </CollapsibleTrigger>

        <CollapsibleContent className="border-t border-slate-100 bg-slate-50/60 px-4 pb-4 pl-[4.25rem]">
          <ContributionScores contributions={contributions} />
          {rowEntries.length > 0 && (
            <div className="mt-2">
              <button
                type="button"
                className="text-xs font-medium text-blue-700 hover:underline"
                onClick={() => setShowRow((value) => !value)}
                aria-expanded={showRow}
              >
                {showRow ? "Hide the full row" : `Show the full row (${rowEntries.length} columns)`}
              </button>
              {showRow && (
                <dl className="mt-2 grid grid-cols-1 gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
                  {rowEntries.map(([key, value]) => (
                    <div key={key} className="flex justify-between gap-3 border-b border-slate-200/70 py-1">
                      <dt className="min-w-0 truncate text-slate-500" title={key}>
                        {key}
                      </dt>
                      <dd className="min-w-0 truncate text-right font-medium text-slate-800" title={displayValue(value)}>
                        {displayValue(value)}
                      </dd>
                    </div>
                  ))}
                </dl>
              )}
            </div>
          )}
        </CollapsibleContent>
      </Collapsible>
    </li>
  );
}
