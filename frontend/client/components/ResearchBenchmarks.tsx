import { useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { authors, publications, surveys } from "@/utils/research";
import { replicationMethods, replications, type Method } from "@/utils/replications";
import { formatCount } from "@/utils/format";
import { ExperimentBenchmarks } from "./ExperimentBenchmarks";
import { BenchmarkSwitch, Score } from "./BenchmarkControls";

const replicationSource = "https://github.com/ipeirotis-org/autoencoders_census/blob/95cfab7671d6efc6e09f5c033fe004a2de5cadda/scripts/misq_revision/results/snap_revision_results.json";
const paperMethods = ["tree", "trimmed"] as const;
const allMethods = Object.keys(replicationMethods) as Method[];

export function SurveyResults({ expanded }: { expanded: boolean }) {
  const methods: readonly Method[] = expanded ? allMethods : paperMethods;
  return (
    <>
      <p className="my-3 text-sm leading-relaxed text-slate-600">
        {expanded ? (
          <>
            The <a href={replicationSource} className="text-blue-700 hover:underline">reanalysis</a> uses
            each survey’s primary check and revised inputs. It includes only one headline condition
            and a smaller public opinion sample. Compare methods within this table.
          </>
        ) : (
          <>
            <a href={publications[0].url} className="text-blue-700 hover:underline">arXiv 2026, Tables 5–7</a>.
            A response counts as flagged if it failed at least one check. The headline survey includes all four conditions.
          </>
        )}
      </p>
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
        {expanded && <p className="px-3 pt-2 text-xs text-slate-600 lg:hidden">Scroll sideways to see all eight methods.</p>}
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Survey results">
          <table className="w-full text-right text-sm tabular-nums text-slate-900" aria-describedby="benchmark-notes">
            <caption className="sr-only">{expanded ? "Reanalysis" : "Paper results"} for nine surveys, ROC AUC</caption>
            <thead className="border-b border-slate-200 bg-slate-50 text-xs text-slate-600">
              <tr>
                <th scope="col" className="sticky left-0 bg-slate-50 px-2 py-3 text-left font-medium sm:px-4">Survey</th>
                <th scope="col" className="hidden px-2 py-3 font-medium sm:table-cell sm:px-3">
                  {expanded ? "Total" : "Flagged / Total"}
                </th>
                {methods.map((field) => (
                  <th key={field} scope="col" className={expanded ? "min-w-20 px-2 py-3 font-medium" : "px-2 py-3 font-medium sm:px-3"}>{replicationMethods[field]}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {surveys.map((survey) => {
                const row = replications[survey.id];
                const count = expanded ? formatCount(row.n)
                  : formatCount(survey.flagged) + " / " + formatCount(survey.respondents);
                return (
                  <tr key={survey.id} className="group hover:bg-slate-50">
                    <th scope="row" className="sticky left-0 bg-white px-2 py-2 text-left font-medium group-hover:bg-slate-50 sm:px-4">
                      <div className={expanded ? "w-32 lg:w-48" : ""}>
                        {survey.topic}
                        <span className="block text-xs font-normal text-slate-600">
                          {expanded && survey.id === "kann2018" ? "Kann et al. (2018)" : survey.source}
                        </span>
                        <span className="block text-xs font-normal text-slate-500 sm:hidden">
                          {count}{expanded ? " respondents" : " flagged"}
                        </span>
                      </div>
                    </th>
                    <td className="hidden whitespace-nowrap px-3 text-slate-600 sm:table-cell">{count}</td>
                    {methods.map((field) => (
                      <Score
                        key={field}
                        value={!expanded && (field === "tree" || field === "trimmed") ? survey[field] : row.scores[field]}
                        n={expanded ? row.scored?.[field] : undefined}
                        digits={expanded ? 3 : 2}
                      />
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div id="benchmark-notes" className="border-t border-slate-200 bg-slate-50 px-4 py-3 text-xs leading-relaxed text-slate-600">
          The trimmed autoencoder (AE) uses the 85th percentile of training losses.
          {expanded
            ? " We report the median AE result across five runs. Smaller counts show how many people a method scored. A dash means the measure was unavailable or had fewer than 100 scores."
            : " Only six people were flagged in the personality survey, so a few responses can change its AUC substantially."}
        </div>
      </div>
      {expanded && (
        <details className="mt-3 text-sm leading-relaxed text-slate-600">
          <summary className="w-fit cursor-pointer font-medium text-blue-700 hover:underline">Methods and coverage</summary>
          <p className="mt-2">
            Ridge MD measures Mahalanobis distance with 10% regularization. PCA uses principal component analysis
            and MCA uses multiple correspondence analysis, each with five components. All three use indicator
            variables for answer categories.
          </p>
          <p className="mt-2">
            IRV measures variability within a person’s answers. Person-total compares their response pattern
            with the sample average. Even-odd compares two halves of their answers. These measures use the
            original item directions and require a set of ordered questions, which the MTurk survey lacks.
            Only 36 people had usable even-odd scores in the public opinion survey.
          </p>
          <p className="mt-2">
            For high school health, the reanalysis excludes the six questions used to define the flag.
            All scores retain their original direction, including AUCs below 0.50.
          </p>
        </details>
      )}
    </>
  );
}

function ResearchPapers() {
  return (
    <section id="papers" aria-labelledby="papers-heading" className="mt-6 scroll-mt-6">
      <h3 id="papers-heading" className="font-semibold">Research behind Aletheia</h3>
      <p className="mt-0.5 text-sm text-slate-600">{authors}</p>
      <ul className="mt-3 grid gap-4 text-sm sm:grid-cols-2 sm:gap-8">
        {publications.map(({ url, title, reference }) => (
          <li key={url}>
            <a className="font-medium leading-snug text-blue-700 hover:underline" href={url} target="_blank" rel="noopener noreferrer">
              {title} <ArrowUpRight aria-hidden="true" className="inline h-3.5 w-3.5" />
            </a>
            <p className="mt-1 text-xs text-slate-600">{reference}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function ResearchBenchmarks() {
  const [expanded, setExpanded] = useState(false);
  return (
    <section id="benchmarks" aria-labelledby="benchmarks-heading" className="scroll-mt-6">
      <h2 id="benchmarks-heading" className="text-xl font-semibold tracking-tight text-slate-900">
        Benchmarks across nine surveys
      </h2>
      <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-600">
        How often does a method rank a flagged response as more unusual than an unflagged one?
        <strong className="font-medium text-slate-900"> ROC AUC</strong> measures this probability.
        Chance is 0.50 and perfect separation is 1.00. Survey checks are imperfect indicators of attention.
      </p>
      <BenchmarkSwitch label="Survey results" options={["Paper results", "Compare 8 methods"]} active={expanded} onChange={setExpanded} />
      <SurveyResults expanded={expanded} />
      <ResearchPapers />
      <ExperimentBenchmarks />
    </section>
  );
}
