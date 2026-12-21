import { useState } from "react";
import { experimentScores } from "@/utils/experimentScores";
import { BenchmarkSwitch, Score } from "./BenchmarkControls";

const sources = [
  {
    study: "Goldammer et al. (2024)",
    paper: "https://doi.org/10.3758/s13428-024-02484-3",
    dataLabel: "Big Five data",
    data: "https://polybox.ethz.ch/index.php/s/88QNfcknKt9JHQm",
  },
  {
    study: "Schroeders et al. (2022)",
    paper: "https://pmc.ncbi.nlm.nih.gov/articles/PMC8725053/",
    dataLabel: "HEXACO data",
    data: "https://osf.io/mct37/",
  },
];

const samples = [
  { n: 481, label: "Study 4" },
  { n: 300, label: "Study 5 subset" },
  { n: 605, label: "Study 2" },
  { n: 450, label: "20% subset" },
  { n: 700, label: "Concealed" },
];

// Each applicable score has a single row. Implementations that differ between
// studies are described in the notes, including the direct checks and timings.
const methods = [
  ["Chow-Liu", "Chow-Liu"],
  ["Trimmed AE", "Autoencoder"],
  ["Pooled Mahalanobis", "Mahalanobis pooled"],
  ["Auto-RPR (experimental)", "Auto-RPR"],
  ["Keyed RPR", "RPR", "RPR adapted"],
  ["Psychometric synonyms", "synonyms"],
  ["Psychometric antonyms", "antonyms", "Antonyms pooled at -0.20"],
  ["Response speed", "RT", "Speed winsorized", "Speed observed"],
  ["Direct checks", "bogus", "Ires"],
];
const moreMethods = [
  ["Straightlining", "Straightlining"],
  ["Chow-Liu with straightliners first", "Constant first"],
  ["Longest identical run", "maxlongstring", "Longest identical run"],
  ["Low variability (IRV)", "IRV", "Low raw variability"],
  ["High keyed variability", "High keyed variability"],
  ["Even-odd inconsistency", "Even-odd inconsistency"],
  ["Reference Mahalanobis", "mahal"],
  ["Point-biserial correlation", "r_pbis"],
  ["Person fit (lz)", "lz"],
  ["Normalized Guttman errors", "Gnormed"],
  ["Person scalability (Ht)", "ht"],
  ["Outfit", "outfit"],
  ["Infit", "infit"],
  ["Individual chi-square", "INDCHI"],
];

export function ExperimentTable({ matched, showAll }: { matched: boolean; showAll: boolean }) {
  const rows = showAll ? [...methods, ...moreMethods] : methods;
  return (
    <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Big Five and HEXACO results">
      <table className="w-full text-right text-sm tabular-nums text-slate-900" aria-describedby="experiment-notes">
        <caption className="sr-only">ROC AUC for assignment to an instruction group, {matched ? "same respondents" : "all available scores"}</caption>
        <thead className="border-b border-slate-200 bg-slate-50 text-xs text-slate-600">
          <tr>
            <th scope="col" rowSpan={2} className="sticky left-0 bg-slate-50 px-2 text-left font-medium sm:px-4">
              Method
              <span className="mt-1 block font-normal">Assigned / Total</span>
            </th>
            <th scope="colgroup" colSpan={2} className="border-x border-blue-100 bg-blue-50 py-2 text-center font-semibold text-blue-900">Big Five</th>
            <th scope="colgroup" colSpan={3} className="bg-slate-100 py-2 text-center font-semibold">German HEXACO</th>
          </tr>
          <tr>
            {samples.map(({ n, label }) => {
              const { cases, commonN, commonCases } = experimentScores[n];
              return (
                <th key={n} scope="col" className="min-w-24 px-2 py-2 font-medium sm:px-3">
                  {label}
                  <span className="mt-0.5 block whitespace-nowrap font-normal">
                    {matched ? commonCases : cases} / {matched ? commonN : n}
                  </span>
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {rows.map(([label, ...keys]) => (
            <tr key={label} className="group hover:bg-slate-50">
              <th scope="row" className="sticky left-0 bg-white px-2 py-2 text-left font-medium group-hover:bg-slate-50 sm:px-4">
                <span className="block w-32 sm:w-auto">{label}</span>
              </th>
              {samples.map(({ n }) => {
                const { scores } = experimentScores[n];
                const key = keys.find((name) => scores[name]);
                const score = key && scores[key];
                if (!score) return <Score key={n} />;
                const [available, count, common] = score;
                return <Score key={n} value={matched ? common : available} n={!matched && count < n ? count : undefined} />;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ExperimentBenchmarks() {
  const [matched, setMatched] = useState(false);
  const [showAll, setShowAll] = useState(false);
  return (
    <section id="experiments" aria-labelledby="experiments-heading" className="mt-7 scroll-mt-6 border-t border-slate-200 pt-5 text-sm text-slate-600">
      <h3 id="experiments-heading" className="text-lg font-semibold tracking-tight text-slate-900">
        Additional benchmarks on Big Five and HEXACO
      </h3>
      <p className="mt-1 max-w-3xl leading-relaxed">
        Here the target is assignment to answer carelessly or quickly on part or all of a 60-item survey.
        Actual effort can differ from the instructions. The HEXACO comparisons overlap.
        The 450-person sample is a subset of Study 2, and the concealed group shares its 361 controls.
      </p>
      <BenchmarkSwitch label="Respondents per method" options={["All available", "Same respondents"]} active={matched} onChange={setMatched} />
      <p className="my-3 leading-relaxed">
        {matched
          ? "Within each sample, every method uses the same people. This excludes 14 people in Study 4, all assigned to answer carelessly."
          : "Each method uses everyone it could score. Smaller counts appear below the AUC. Select “Same respondents” to compare on identical groups."}
      </p>
      <p className="mb-2 text-xs md:hidden">Scroll sideways to see all five samples.</p>
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
        <ExperimentTable matched={matched} showAll={showAll} />
        <button
          type="button"
          aria-expanded={showAll}
          onClick={() => setShowAll(!showAll)}
          className="w-full border-t border-slate-200 py-2.5 font-medium text-blue-700 hover:bg-blue-50 hover:underline"
        >
          {showAll ? "Show fewer methods" : "Show all " + (methods.length + moreMethods.length) + " methods"}
        </button>
        <p id="experiment-notes" className="border-t border-slate-200 bg-slate-50 px-4 py-3 text-xs leading-relaxed">
          A dash means the method was unavailable for that sample. Each sample has one Chow-Liu fit and one
          medium autoencoder fit with 80th-percentile trimming. Both rank the full sample, including training
          responses. These AUCs measure how well the scores separate groups within each survey.
        </p>
      </div>
      <details className="mt-3 leading-relaxed">
        <summary className="w-fit cursor-pointer font-medium text-blue-700 hover:underline">How the methods and samples differ</summary>
        <div className="mt-2 max-w-3xl space-y-2">
          <p>
            <strong>Responses alone.</strong> Chow-Liu uses the entire file for fitting and the autoencoder trains on 80% of it.
            Pooled Mahalanobis uses each sample’s raw answers. Straightlining means giving the same answer to all 60 items.
            An exploratory ranking puts those responses first, then uses Chow-Liu for everyone else.
          </p>
          <p>
            <strong>Reliability.</strong> Resampled personal reliability (RPR) compares scores on random halves of each trait.
            Keyed RPR uses the scoring guide, with 100 splits for HEXACO. Auto-RPR infers item groups and scoring directions
            from responses. Some correlations are undefined for people who give identical answers throughout.
          </p>
          <p>
            <strong>Big Five.</strong> We use second-round responses and the authors’ scores. The authors used known
            careful respondents to select item pairs and estimate reference distributions. Direct checks use
            infrequent answers in Study 4 and instructed responses in Study 5. Speed uses item times.
          </p>
          <p>
            <strong>HEXACO.</strong> The 20% subset has 90 assigned cases among 450 people. The concealed group was
            asked to hide its rushing. Antonyms use item pairs with correlations below −0.20 after reverse scoring.
            Speed uses page times with extreme values capped, except in the concealed comparison, which uses mean item time.
          </p>
          <p>
            <strong>Published classification results.</strong> Schroeders et al. (Table 3) report balanced accuracy
            on repeated holdouts for gradient boosting with answers (0.60), timing (0.64) or both (0.66), and
            multidimensional IRT person fit (0.54). Those figures use a different metric and evaluation design
            from the ROC AUCs above.
          </p>
        </div>
      </details>
      <ul className="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-sm">
        {sources.map(({ study, paper, dataLabel, data }) => (
          <li key={study}>
            <a href={paper} className="text-blue-700 hover:underline" target="_blank" rel="noopener noreferrer">{study}</a>
            {" · "}
            <a href={data} className="text-blue-700 hover:underline" target="_blank" rel="noopener noreferrer">{dataLabel}</a>
          </li>
        ))}
      </ul>
    </section>
  );
}
