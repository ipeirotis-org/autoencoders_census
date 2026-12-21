import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight } from "lucide-react";
import { fetchSampleCatalog } from "@/utils/samples";
import { formatCount, formatShare } from "@/utils/format";
import { ResearchBenchmarks } from "./ResearchBenchmarks";

export function SampleGallery() {
  return (
    <div id="samples" className="scroll-mt-6 space-y-8">
      <SampleCards />
      <ResearchBenchmarks />
    </div>
  );
}

/**
 * Cards for the pre-processed sample analyses. They load from static JSON,
 * so the cards can be omitted if no samples are deployed. The independent
 * research benchmarks below them are available either way.
 */
function SampleCards() {
  const { data: samples = [], isLoading } = useQuery({
    queryKey: ["samples"],
    queryFn: fetchSampleCatalog,
    staleTime: Infinity,
  });

  if (isLoading || samples.length === 0) return null;

  return (
    <section aria-labelledby="samples-heading">
      <h2 id="samples-heading" className="text-xl font-semibold tracking-tight text-slate-900">
        See it on real surveys first
      </h2>
      <p className="mt-1 max-w-3xl text-sm text-slate-600">
        These public survey datasets have already been analyzed. Each one comes with its own
        attention check or screen, so you can see how the rows flagged here line up with respondents
        the survey itself had reason to doubt.
      </p>
      <ul className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
        {samples.map((sample) => (
          <li key={sample.id}>
            <Link
              to={`/sample/${sample.id}`}
              className="group flex h-full flex-col rounded-xl border border-slate-200 bg-white p-4 transition hover:border-blue-400 hover:shadow-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
            >
              <h3 className="text-base font-semibold text-slate-900">{sample.title}</h3>
              <p className="mt-1 text-sm text-slate-600">{sample.population}</p>
              <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-2 text-xs">
                <div>
                  <dt className="text-slate-500">Respondents</dt>
                  <dd className="text-sm font-medium tabular-nums text-slate-900">{formatCount(sample.rows)}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Questions</dt>
                  <dd className="text-sm font-medium tabular-nums text-slate-900">{formatCount(sample.columns)}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Flagged by the survey</dt>
                  <dd className="text-sm font-medium tabular-nums text-slate-900">{formatShare(sample.baseRate)}</dd>
                </div>
                {typeof sample.auc === "number" && (
                  <div>
                    <dt className="text-slate-500">Agreement (AUC)</dt>
                    <dd className="text-sm font-medium tabular-nums text-slate-900">{sample.auc.toFixed(2)}</dd>
                  </div>
                )}
              </dl>
              <p className="mt-3 flex-1 text-xs text-slate-500">{sample.citation}</p>
              <span className="mt-3 inline-flex items-center gap-1 text-sm font-medium text-blue-700">
                View the analysis
                <ArrowRight className="h-4 w-4 transition group-hover:translate-x-0.5" aria-hidden />
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
