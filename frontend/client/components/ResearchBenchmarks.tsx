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

export function ResearchBenchmarks() {
  return (
    <section id="benchmarks" aria-labelledby="benchmarks-heading" className="scroll-mt-6">
      <h2 id="benchmarks-heading" className="text-xl font-semibold tracking-tight text-slate-900">
        How well do the models spot rushed answers?
      </h2>
      <p className="mt-1 max-w-3xl text-sm text-slate-600">
        Researchers randomly assigned people to answer carefully or rush through part or all of a
        survey. We scored 60 questions without using attention checks, then compared the rankings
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
      <details className="mt-3 text-sm text-slate-600">
        <summary className="w-fit cursor-pointer font-medium text-blue-700 hover:underline">
          Study design and sources
        </summary>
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
    </section>
  );
}
