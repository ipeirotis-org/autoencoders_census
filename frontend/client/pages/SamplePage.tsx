/**
 * A pre-processed sample analysis: one public survey dataset, scored the
 * same way an upload is, next to what the survey's own attention check or
 * screen says about the same respondents.
 */

import { Link, useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { OutlierTable } from "@/components/results/OutlierTable";
import { DecileChart } from "@/components/results/DecileChart";
import { fetchSample, type Sample } from "@/utils/samples";
import { formatCount, formatShare } from "@/utils/format";

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <p className="text-2xl font-semibold tabular-nums tracking-tight text-slate-900">{value}</p>
      <p className="mt-1 text-xs leading-relaxed text-slate-600">{label}</p>
    </div>
  );
}

function Validation({ sample }: { sample: Sample }) {
  const { validation, stats } = sample;
  const topTenth = validation.captured.find((item) => item.fraction === 0.1);
  const listed = sample.outliers.length;
  const listedFlagged = sample.outliers.filter((row) => row.flagged_by_check).length;

  return (
    <section aria-labelledby="validation-heading" className="space-y-4">
      <div>
        <h2 id="validation-heading" className="text-xl font-semibold tracking-tight text-slate-900">
          How the scores line up with the survey&apos;s own check
        </h2>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-600">{validation.check}</p>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-600">
          The model never saw this label. A check like this is itself an imperfect signal, so
          agreement well above chance is what to look for, and full agreement is not expected.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <Stat
          value={formatShare(validation.baseRate)}
          label={`of respondents are flagged by the survey (${formatCount(validation.flagged)} of ${formatCount(stats.total_rows)})`}
        />
        {topTenth && topTenth.share !== null && (
          <Stat
            value={formatShare(topTenth.share)}
            label="of them are among the 10% of rows scored least typical. Scores with no information would find 10%."
          />
        )}
        {typeof validation.auc === "number" && (
          <Stat
            value={validation.auc.toFixed(2)}
            label="AUC: the chance that a flagged respondent scores higher than an unflagged one. 0.50 is a coin flip."
          />
        )}
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-4">
        <h3 className="text-sm font-semibold text-slate-900">
          Share flagged by the survey, by how typical the row is
        </h3>
        <p className="mb-2 mt-0.5 text-xs text-slate-500">
          Respondents sorted by score and split into ten equal groups.
        </p>
        <DecileChart
          deciles={validation.deciles}
          baseRate={validation.baseRate}
          flaggedPhrase="are flagged by the survey"
        />
      </div>

      <p className="text-sm text-slate-600">
        Of the {listed} rows listed below, {listedFlagged} {listedFlagged === 1 ? "is" : "are"} also
        flagged by the survey. Random picking would give about{" "}
        {Math.max(0, Math.round(listed * validation.baseRate * 10) / 10)}.
      </p>
    </section>
  );
}

export default function SamplePage() {
  const { id = "" } = useParams();
  const { data: sample, isLoading, isError } = useQuery({
    queryKey: ["sample", id],
    queryFn: () => fetchSample(id),
    staleTime: Infinity,
    retry: false,
  });

  if (isLoading) {
    return (
      <div className="flex justify-center py-24" role="status" aria-label="Loading">
        <div className="h-10 w-10 animate-spin rounded-full border-4 border-blue-600 border-t-transparent" />
      </div>
    );
  }

  if (isError || !sample) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-10">
        <div className="rounded-2xl border border-slate-200 bg-white p-6">
          <h1 className="text-xl font-semibold text-slate-900">That sample doesn&apos;t exist</h1>
          <Button asChild className="mt-4">
            <Link to="/#samples">See the available samples</Link>
          </Button>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 py-10">
      <header>
        <p className="text-sm text-slate-500">
          <Link to="/" className="text-blue-700 hover:underline">
            Home
          </Link>{" "}
          /{" "}
          <Link to="/#samples" className="text-blue-700 hover:underline">
            Samples
          </Link>
        </p>
        <h1 className="mt-1 text-3xl font-bold tracking-tight text-slate-900">{sample.title}</h1>
        <p className="mt-2 max-w-3xl text-base text-slate-600">
          {sample.topic}. {sample.population}. {formatCount(sample.stats.total_rows)} respondents,{" "}
          {formatCount(sample.stats.analyzed_columns)} questions analyzed with the Chow-Liu tree, the
          same way an uploaded file is.
          {sample.note ? ` ${sample.note}` : ""}
        </p>
        <div className="mt-4">
          <Button asChild>
            <Link to="/">Try it on your own data</Link>
          </Button>
        </div>
      </header>

      <Validation sample={sample} />

      <section aria-labelledby="rows-heading" className="space-y-3">
        <h2 id="rows-heading" className="text-xl font-semibold tracking-tight text-slate-900">
          The {sample.outliers.length} least typical respondents
        </h2>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-600">
          Open a row to see which answers made it stand out and how rare each answer is in this
          survey. This is the same view you get for your own file.
        </p>
        <OutlierTable
          outliers={sample.outliers}
          modelType={sample.modelType}
          title="Least typical respondents"
          initiallyOpen={2}
          checkLabel="Also flagged by the survey"
        />
      </section>

      <section aria-labelledby="source-heading" className="rounded-lg border border-slate-200 bg-white p-4 text-sm">
        <h2 id="source-heading" className="font-semibold text-slate-900">
          Data source
        </h2>
        <p className="mt-1 text-slate-700">{sample.reference}</p>
        <p className="mt-2 text-slate-600">
          Data:{" "}
          <a href={sample.sourceUrl} className="text-blue-700 hover:underline" rel="noopener noreferrer" target="_blank">
            {sample.sourceLabel}
          </a>
          {sample.license && (
            <>
              {" "}
              · License:{" "}
              {sample.licenseUrl ? (
                <a href={sample.licenseUrl} className="text-blue-700 hover:underline" rel="noopener noreferrer" target="_blank">
                  {sample.license}
                </a>
              ) : (
                sample.license
              )}
            </>
          )}
          {sample.doi && (
            <>
              {" "}
              · DOI:{" "}
              <a href={`https://doi.org/${sample.doi}`} className="text-blue-700 hover:underline" rel="noopener noreferrer" target="_blank">
                {sample.doi}
              </a>
            </>
          )}
        </p>
        <p className="mt-2 text-xs text-slate-500">
          Only the answers shown in the rows above are reproduced here. The full dataset is
          available from the source.
        </p>
      </section>
    </div>
  );
}
