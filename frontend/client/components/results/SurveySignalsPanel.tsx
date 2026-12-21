import type { SurveySignals } from "@shared/api";
import { cn } from "@/lib/utils";
import { formatCount } from "@/utils/format";

const relationshipLabels = {
  limited: "Limited data",
  weak: "Weak relationships",
  moderate: "Moderate relationships",
  strong: "Strong relationships",
};

/** Context for interpreting a ranking, separate from the model's scores. */
export function SurveySignalsPanel({ signals }: { signals?: SurveySignals | null }) {
  if (!signals) return null;
  const { dependency, auto_rpr: reliability, straightlining, timing } = signals;
  const caution = dependency?.level === "limited" || dependency?.level === "weak";
  return (
    <section
      aria-labelledby="survey-signals-heading"
      className="rounded-lg border border-slate-200 bg-white p-4 text-xs leading-relaxed text-slate-600"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="survey-signals-heading" className="text-sm font-semibold text-slate-900">
          How closely are the answers related?
        </h2>
        {dependency && (
          <span className={cn(
            "rounded-full px-2 py-0.5 font-medium",
            caution ? "bg-amber-100 text-amber-900" : "bg-slate-100 text-slate-800",
          )}>
            {relationshipLabels[dependency.level]}
          </span>
        )}
      </div>
      {dependency && (
        <p className="mt-1">
          {dependency.message}
          {dependency.level === "limited" && " Treat the ranking with caution."}
        </p>
      )}
      <p className="mt-3 border-t border-slate-200 pt-3 font-medium text-slate-800">
        These additional checks help you review rows without changing the ranking.
      </p>
      <dl className={cn("mt-2 grid gap-3", timing ? "sm:grid-cols-3" : "sm:grid-cols-2")}>
        {reliability && (
          <div>
            <dt className="font-semibold text-slate-900">Auto-RPR (experimental)</dt>
            <dd>
              {reliability.available ? (
                <>
                  Estimates personal reliability from {formatCount(reliability.groups)} inferred groups
                  of numeric ratings. Lower values mean less consistent answers.
                </>
              ) : reliability.message}
            </dd>
          </div>
        )}
        {straightlining && (
          <div>
            <dt className="font-semibold text-slate-900">Straightlining</dt>
            <dd>
              {straightlining.available ? (
                <>
                  {formatCount(straightlining.flagged_rows)} {straightlining.flagged_rows === 1 ? "row has" : "rows have"}{" "}
                  the same answer on all {formatCount(straightlining.items)} questions, with no blanks.{' '}
                  Use the straightlined column in the CSV to find them across the full survey.
                </>
              ) : straightlining.message}
            </dd>
          </div>
        )}
        {timing && (
          <div>
            <dt className="font-semibold text-slate-900">Response time</dt>
            <dd>
              <span className="font-mono">{timing.column}</span>
              {Number.isFinite(timing.median_seconds) ? (
                <> has a median of {formatCount(timing.median_seconds)} seconds across{" "}
                  {formatCount(timing.valid_rows)} valid times. Lower percentiles mean faster responses.
                </>
              ) : <span className="block">{timing.message}</span>}
            </dd>
          </div>
        )}
      </dl>
      {(Number.isFinite(dependency?.score) || reliability?.available) && (
        <details className="mt-2">
          <summary className="cursor-pointer text-blue-700 hover:underline">How these estimates work</summary>
          {Number.isFinite(dependency?.score) && (
            <p className="mt-2">
              Aletheia finds related question pairs in one half of the sample and measures their
              association in the other, then swaps halves. The association score was{" "}
              {dependency.score.toFixed(2)} on a 0â€“1 scale using {formatCount(dependency.rows_used)} rows
              and {formatCount(dependency.columns_used)} questions. This score measures association and cannot tell
              you how accurately the model identifies rushed responses.
            </p>
          )}
          {reliability?.available && (
            <p className="mt-2">
              Auto-RPR compares answers across {formatCount(reliability.resamples)} random splits of{" "}
              {formatCount(reliability.items)} questions. It could estimate consistency for{" "}
              {formatCount(reliability.scored_rows)} respondents. The inferred groups and scoring
              directions may differ from your questionnaireâ€™s scoring key.
            </p>
          )}
        </details>
      )}
    </section>
  );
}
