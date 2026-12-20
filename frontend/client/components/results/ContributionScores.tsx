import { formatShare } from "@/utils/format";

export interface Contribution {
  column: string;
  /** Share of this row's score that the column accounts for (0..100). */
  percentage: number;
  /** The row's value in this column. */
  value?: string;
  /** Share of all rows with the same value in this column (0..1). */
  share?: number;
  /** The row's answer as the worker recorded it (uploads). */
  actual?: string | number | null;
  /** The answer the model expected from the row's other answers (uploads). */
  predicted?: string | number | null;
}

function shown(value: string | number | null | undefined): string | undefined {
  if (value === null || value === undefined || value === "") return undefined;
  return String(value);
}

interface ContributionScoresProps {
  contributions: Contribution[];
}

function formatValue(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === "") return "—";
  return String(value);
}

/**
 * Why a row was flagged: the columns that account for most of its score,
 * with the answer the row gave and, when known, how common that answer is.
 *
 * One hue throughout. The bar length carries the magnitude and the number
 * beside it says the same thing, so nothing depends on color alone.
 */
export function ContributionScores({ contributions }: ContributionScoresProps) {
  if (contributions.length === 0) {
    return <p className="py-3 text-sm text-slate-500">No per-column breakdown was recorded for this row.</p>;
  }
  const largest = Math.max(...contributions.map((item) => item.percentage), 1);

  return (
    <div className="py-3">
      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
        Answers that made this row stand out
      </h4>
      <ul className="space-y-2">
        {contributions.map(({ column, percentage, value, share, actual, predicted }) => {
          const answer = shown(value) ?? shown(actual);
          const expected = shown(predicted);
          return (
            <li key={column} className="grid grid-cols-[minmax(0,1fr)_6rem] items-center gap-x-4 sm:grid-cols-[minmax(0,1fr)_10rem]">
              <div className="min-w-0">
                <p className="truncate text-sm text-slate-900" title={column}>
                  <span className="font-medium">{column}</span>
                  {answer !== undefined && (
                    <>
                      <span className="text-slate-400"> = </span>
                      <span>{answer}</span>
                    </>
                  )}
                </p>
                {expected !== undefined && expected !== answer && (
                  <p className="truncate text-xs text-slate-500" title={`Expected ${expected}`}>
                    The model expected <span className="font-medium text-slate-700">{expected}</span>
                  </p>
                )}
                {typeof share === "number" && (
                  <p className="text-xs text-slate-500">
                    {formatShare(share)} of respondents gave this answer
                  </p>
                )}
              </div>
              <div className="flex items-center gap-2" title={`${percentage.toFixed(1)}% of this row's score`}>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200" aria-hidden>
                  <div
                    className="h-full rounded-full bg-[#257de0]"
                    style={{ width: `${Math.max(2, (percentage / largest) * 100)}%` }}
                  />
                </div>
                <span className="w-11 shrink-0 text-right text-xs tabular-nums text-slate-600">
                  {percentage.toFixed(1)}%
                </span>
              </div>
            </li>
          );
        })}
      </ul>
      <p className="mt-2 text-xs text-slate-500">
        Percentages are each column&apos;s share of this row&apos;s score.
      </p>
    </div>
  );
}
