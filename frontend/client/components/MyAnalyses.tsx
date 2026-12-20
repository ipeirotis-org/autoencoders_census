import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { listJobs, type JobSummary } from "@/utils/api";
import { useCurrentUser } from "@/hooks/useCurrentUser";
import { formatAgo, formatDay, methodLabel } from "@/utils/format";
import { useSignInHref } from "@/components/layout/SiteLayout";

const STATUS_TEXT: Record<string, string> = {
  queued: "Queued",
  processing: "Running",
  training: "Running",
  scoring: "Running",
  complete: "Ready",
  error: "Failed",
  canceled: "Canceled",
};

function StatusPill({ status }: { status: string }) {
  const tone =
    status === "complete"
      ? "border-emerald-300 bg-emerald-50 text-emerald-900"
      : status === "error"
        ? "border-red-300 bg-red-50 text-red-900"
        : status === "canceled"
          ? "border-slate-300 bg-slate-100 text-slate-700"
          : "border-blue-300 bg-blue-50 text-blue-900";
  return (
    <span className={`inline-flex rounded-full border px-2 py-0.5 text-[11px] font-medium ${tone}`}>
      {STATUS_TEXT[status] ?? status}
    </span>
  );
}

const isRunning = (job: JobSummary) =>
  job.status !== "complete" && job.status !== "error" && job.status !== "canceled";

/**
 * Analyses that belong to this browser (no account) or to the signed-in
 * account. Renders nothing until there is at least one, so a first-time
 * visitor sees no empty box.
 */
export function MyAnalyses() {
  const { user } = useCurrentUser();
  const signInHref = useSignInHref();
  const { data: jobs = [] } = useQuery({
    queryKey: ["jobs", user?.id ?? "guest"],
    queryFn: listJobs,
    // Keep the list fresh while something is still running.
    refetchInterval: (query) => ((query.state.data ?? []).some(isRunning) ? 5000 : false),
  });

  if (jobs.length === 0) return null;

  const soonestExpiry = jobs
    .map((job) => job.expiresAt)
    .filter((value): value is string => Boolean(value))
    .sort()[0];

  return (
    <section aria-labelledby="analyses-heading">
      <h2 id="analyses-heading" className="text-xl font-semibold tracking-tight text-slate-900">
        Your analyses
      </h2>
      {!user && (
        <p className="mt-1 text-sm text-slate-600">
          Available in this browser for 7 days after each upload
          {soonestExpiry ? ` (the oldest until ${formatDay(soonestExpiry)})` : ""}.{" "}
          <Link to={signInHref} className="font-medium text-blue-700 hover:underline">
            Sign in
          </Link>{" "}
          to keep them and open them on other devices.
        </p>
      )}
      <ul className="mt-3 divide-y divide-slate-200 overflow-hidden rounded-xl border border-slate-200 bg-white">
        {jobs.map((job) => (
          <li key={job.jobId}>
            <Link
              to={`/job/${job.jobId}`}
              className="flex items-center gap-3 px-4 py-3 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-blue-500"
            >
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-medium text-slate-900">
                  {job.fileName || "Untitled upload"}
                </span>
                <span className="block text-xs text-slate-500">
                  {methodLabel(job.modelType)}
                  {job.createdAt ? ` · ${formatAgo(job.createdAt)}` : ""}
                </span>
              </span>
              <StatusPill status={job.status} />
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
