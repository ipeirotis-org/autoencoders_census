import { ArrowUpRight } from "lucide-react";
import { authors, publications, surveys } from "@/utils/research";
import { formatCount } from "@/utils/format";

const models = [
  { field: "tree", name: "Chow–Liu" },
  { field: "trimmed", name: "Trimmed AE" },
  { field: "standard", name: "Standard AE" },
  { field: "linear", name: "Linear AE" },
  { field: "icis", name: "AE" },
] as const;

function SurveyResults() {
  return (
    <div className="mt-4 overflow-hidden rounded-xl border border-slate-200 bg-white">
      <table className="block w-full text-sm tabular-nums text-slate-900 md:table" aria-describedby="benchmark-notes">
        <caption className="sr-only">Detection ROC AUC for nine surveys by paper and model</caption>
        <thead className="block bg-slate-50 text-xs text-slate-600 md:table-header-group">
          <tr className="grid grid-cols-5 border-b border-slate-200 md:table-row">
            <th scope="col" rowSpan={2} className="hidden px-4 text-left font-medium md:table-cell">
              Survey
            </th>
            <th scope="col" rowSpan={2} className="hidden px-3 text-right font-medium md:table-cell">
              Flagged / Total
            </th>
            <th scope="colgroup" colSpan={4} className="col-span-4 bg-blue-50 py-2 font-semibold text-blue-900 md:border-l md:border-blue-100">
              arXiv 2026
            </th>
            <th scope="col" className="border-l border-slate-200 py-2 font-semibold">ICIS 2025</th>
          </tr>
          <tr className="grid grid-cols-5 items-stretch border-b border-slate-200 md:table-row">
            {models.map(({ field, name }) => (
              <th key={field} scope="col" className="border-slate-200 px-1 py-2 font-medium last:border-l md:first:border-l">
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="block divide-y divide-slate-100 md:table-row-group">
          {surveys.map((survey) => (
            <tr key={survey.source} className="grid grid-cols-5 items-center hover:bg-slate-50 md:table-row">
              <th scope="row" className="col-span-3 py-2 pl-3 text-left font-medium md:px-4">
                {survey.topic}
                <span className="block text-xs font-normal text-slate-500">{survey.source}</span>
              </th>
              <td className="col-span-2 whitespace-nowrap px-3 text-right text-slate-600">
                <span className="block text-xs md:hidden">Flagged / Total</span>
                {formatCount(survey.flagged)} / {formatCount(survey.respondents)}
              </td>
              {models.map(({ field }) => (
                <td
                  key={field}
                  className="border-slate-200 pb-2 text-center last:border-l last:bg-slate-50/60 md:py-2 md:[&:nth-child(3)]:border-l"
                >
                  {survey[field].toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p id="benchmark-notes" className="border-t border-slate-200 bg-slate-50 px-4 py-3 text-xs leading-relaxed text-slate-600">
        <strong className="font-semibold">AE</strong> means autoencoder. The trimmed model uses the 85th percentile
        of training losses. ICIS reports an earlier autoencoder experiment. The sample analyses above use
        Aletheia’s current settings, so their scores can differ from the papers.
      </p>
    </div>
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
  return (
    <section id="benchmarks" aria-labelledby="benchmarks-heading" className="scroll-mt-6">
      <h2 id="benchmarks-heading" className="text-xl font-semibold tracking-tight text-slate-900">
        Benchmarks across nine surveys
      </h2>
      <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-600">
        How often does a model rank a flagged response as more unusual than an unflagged one?
        The papers report this probability as <strong className="font-medium text-slate-900">ROC AUC</strong>,
        with 0.50 for chance and 1.00 for perfect separation. Each survey’s checks give an imperfect
        indication of attention.
      </p>
      <SurveyResults />
      <details className="mt-3 text-sm text-slate-600">
        <summary className="w-fit cursor-pointer font-medium text-blue-700 hover:underline">
          How the surveys flagged responses
        </summary>
        <p className="mt-2 max-w-3xl leading-relaxed">
          The rows follow the dataset labels in the two papers. For surveys with multiple reported
          checks, the table uses the “Union” result, which counts anyone who failed at least one.
          The headline survey includes all four conditions. The high school survey used a pattern
          of extreme answers. Only six people were flagged on the personality survey, so a few
          responses can change its AUC substantially.
        </p>
      </details>
      <ResearchPapers />
      <ExternalExperiments />
    </section>
  );
}

// Aletheia runs on the original 60 items, including every scored respondent
// in each sample. Keep the public comparison aggregate-only.
const studies = [
  { name: "Big Five, Study 4", rushed: 240, total: 481, tree: 0.832, neural: 0.722 },
  { name: "Big Five, Study 5 subset", rushed: 60, total: 300, tree: 0.863, neural: 0.784 },
  { name: "German HEXACO, Study 2", rushed: 244, total: 605, tree: 0.57, neural: 0.528 },
  { name: "German HEXACO, concealed rushing", rushed: 339, total: 700, tree: 0.523, neural: 0.486 },
];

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

function ExternalExperiments() {
  return (
    <details className="mt-6 border-t border-slate-200 pt-4 text-sm text-slate-600">
      <summary className="w-fit cursor-pointer font-medium text-slate-700 hover:text-blue-700 hover:underline">
        Additional experiments with instructed rushing
      </summary>
      <p className="mt-3 max-w-3xl leading-relaxed">
        In two independent research projects, participants received instructions to answer carefully
        or rush through part or all of a survey. We compared Aletheia’s rankings on 60 questions
        with those assignments. Actual effort may have differed from the instructions.
      </p>
      <div className="mt-4 rounded-xl border border-slate-200 bg-white">
        <table className="w-full text-right text-sm tabular-nums text-slate-900">
          <caption className="sr-only">
            Aletheia ROC AUC by experiment and model. Higher scores indicate better separation.
          </caption>
          <thead className="border-b border-slate-200 text-xs text-slate-600">
            <tr>
              <th scope="col" className="px-2 py-3 text-left font-medium sm:px-4">Survey</th>
              <th scope="col" className="hidden px-4 py-3 font-medium sm:table-cell">Asked to rush</th>
              <th scope="col" className="px-2 py-3 font-medium sm:px-4">Chow-Liu AUC</th>
              <th scope="col" className="px-2 py-3 font-medium sm:px-4">Autoencoder AUC</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {studies.map(({ name, rushed, total, tree, neural }) => (
              <tr key={name}>
                <th scope="row" className="px-2 py-2.5 text-left font-medium sm:px-4">
                  {name}
                  <span className="mt-0.5 block text-xs font-normal text-slate-600 sm:hidden">
                    {rushed} of {total} asked to rush
                  </span>
                </th>
                <td className="hidden px-4 py-2.5 text-slate-600 sm:table-cell">{rushed} of {total}</td>
                <td className="px-2 py-2.5 sm:px-4">{tree.toFixed(3)}</td>
                <td className="px-2 py-2.5 sm:px-4">{neural.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="rounded-b-xl border-t border-slate-200 bg-slate-50 px-3 py-3 text-sm text-slate-600 sm:px-4">
          <strong className="font-medium text-slate-900">AUC</strong> is the chance that a person
          asked to rush ranks as more unusual than a person asked to answer carefully, when we pick
          one of each at random. Both models scored near chance (0.50) for concealed rushing.
        </p>
      </div>
      <p className="mt-2 max-w-3xl">
        We ran the Chow-Liu tree and medium autoencoder once per sample. Each model learned
        from the same rows it ranked. We used second-round answers from two separate Big Five
        studies. The HEXACO comparisons share 361 controls. In the second comparison, researchers
        asked the other 339 people to hide their rushing (footnote 4 in Schroeders et al.).
      </p>
      <ul className="mt-2 space-y-1">
        {sources.map(({ study, paper, dataLabel, data }) => (
          <li key={study}>
            <a href={paper} className="text-blue-700 hover:underline" target="_blank" rel="noopener noreferrer">
              {study}
            </a>
            {" · "}
            <a href={data} className="text-blue-700 hover:underline" target="_blank" rel="noopener noreferrer">
              {dataLabel}
            </a>
          </li>
        ))}
      </ul>
    </details>
  );
}
