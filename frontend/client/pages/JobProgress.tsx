/**
 * One analysis: progress while it runs, results when it is done.
 *
 * The page can be reached three ways, and the server decides which applies:
 *   - by the browser that uploaded the file (no account needed),
 *   - by the signed-in account that owns it,
 *   - by anyone holding the page address with its `?key=` share key.
 * The first two are "owner" access and can cancel, delete and ask for an
 * email. The third is read-only.
 */

import { useEffect, type ReactNode } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { useJobPolling } from "@/hooks/useJobPolling";
import { useJobCancellation } from "@/hooks/useJobCancellation";
import { useCurrentUser } from "@/hooks/useCurrentUser";
import { resolveJobError } from "@/utils/jobErrors";
import { ApiError, exportUrl, fetchConfig, type PublicJob } from "@/utils/api";
import { formatCount, formatDay, formatFileSize, methodLabel, parseDate } from "@/utils/format";
import { useSignInHref } from "@/components/layout/SiteLayout";
import { StageIndicator } from "@/components/progress/StageIndicator";
import { DualProgressBar } from "@/components/progress/DualProgressBar";
import { JobMetadata } from "@/components/progress/JobMetadata";
import { OutlierTable } from "@/components/results/OutlierTable";
import { SurveySignalsPanel } from "@/components/results/SurveySignalsPanel";
import { ReconstructionErrorHistogram } from "@/components/results/ReconstructionErrorHistogram";
import { DeleteJobDialog } from "@/components/results/DeleteJobDialog";
import { ShareLink } from "@/components/results/ShareLink";
import { EmailNotifyBox } from "@/components/results/EmailNotifyBox";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";

/**
 * Derive an approximate overall progress percentage from the job status,
 * since the worker doesn't write stageProgress/overallProgress fields.
 * This prevents the bars from showing 0% throughout the entire run.
 */
function deriveOverallProgress(status: string): number {
  switch (status) {
    case "queued":
      return 5;
    case "processing":
      return 20;
    case "training":
      return 50;
    case "scoring":
      return 80;
    case "complete":
    case "error":
    case "canceled":
      return 100;
    default:
      return 0;
  }
}

/** True once the 7-day file retention has passed. */
function isJobExpired(createdAt: string | null): boolean {
  const created = parseDate(createdAt);
  if (!created) return false;
  return Date.now() > created.getTime() + 7 * 24 * 60 * 60 * 1000;
}

function Shell({ children }: { children: ReactNode }) {
  return <div className="mx-auto max-w-3xl space-y-5 px-4 py-10">{children}</div>;
}

/** Shown when the server will not show this job to this visitor. */
function NotAvailable() {
  const { user } = useCurrentUser();
  const signInHref = useSignInHref();
  return (
    <Shell>
      <div className="rounded-2xl border border-slate-200 bg-white p-6">
        <h1 className="text-xl font-semibold text-slate-900">This analysis isn&apos;t available here</h1>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          Analyses run without an account can be opened from the browser that started them, or
          from their share link, for 7 days. After that they are no longer available.
          {!user && " If you saved this one to an account, sign in to open it."}
        </p>
        <div className="mt-4 flex flex-wrap gap-3">
          {!user && (
            <Button asChild>
              <Link to={signInHref}>Sign in</Link>
            </Button>
          )}
          <Button asChild variant="outline">
            <Link to="/">Analyze a file</Link>
          </Button>
        </div>
      </div>
    </Shell>
  );
}

function ColumnSummary({ stats, timeColumn }: { stats: PublicJob["stats"]; timeColumn?: string }) {
  const kept: Array<{ name: string }> = Array.isArray(stats?.kept_columns) ? stats.kept_columns : [];
  const ignored: Array<{ name: string; unique_values?: number }> = Array.isArray(stats?.ignored_columns)
    ? stats.ignored_columns
    : [];
  if (typeof stats?.total_rows !== "number" && kept.length === 0 && ignored.length === 0) return null;

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <dl className="grid grid-cols-3 gap-4 text-sm">
        <div>
          <dt className="text-xs text-slate-500">Rows</dt>
          <dd className="text-lg font-semibold tabular-nums text-slate-900">{formatCount(stats?.total_rows) || "—"}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Columns analyzed</dt>
          <dd className="text-lg font-semibold tabular-nums text-slate-900">{kept.length}</dd>
        </div>
        <div>
          <dt className="text-xs text-slate-500">Columns set aside</dt>
          <dd className="text-lg font-semibold tabular-nums text-slate-900">{ignored.length}</dd>
        </div>
      </dl>
      {ignored.length > 0 && (
        <details className="mt-3 text-xs text-slate-600">
          <summary className="cursor-pointer select-none text-blue-700 hover:underline">
            Which columns were set aside, and why
          </summary>
          <p className="mt-2">
            Aletheia scores questions with 2 to 9 distinct values.
            {timeColumn && " The response time column is reserved for review."}
          </p>
          <ul className="mt-2 flex flex-wrap gap-1.5">
            {ignored.map((column) => (
              <li key={column.name} className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono">
                {column.name}
                {column.name === timeColumn ? (
                  <span className="font-sans text-slate-600"> (response time)</span>
                ) : typeof column.unique_values === "number" && (
                  <span className="text-slate-400"> ({column.unique_values})</span>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

export default function JobProgress() {
  const { id } = useParams();
  const [searchParams] = useSearchParams();
  const keyFromUrl = searchParams.get("key");
  const { data: job, isLoading, error, refetch } = useJobPolling(id || null, keyFromUrl);
  const { mutate: cancelJob } = useJobCancellation();
  const { user } = useCurrentUser();
  const signInHref = useSignInHref();
  const { data: config } = useQuery({ queryKey: ["config"], queryFn: fetchConfig, staleTime: Infinity });

  const isOwner = job?.access === "owner";
  const isGuestOwner = isOwner && job?.ownerKind === "guest";
  const shareKey = job?.shareKey;

  // Without an account, the address bar is the only handle on this page.
  // Put the share key in it so a bookmark, or the address pasted into
  // another browser, keeps working until the analysis expires.
  // replaceState (rather than router navigation) leaves the polling query
  // untouched, so nothing reloads.
  useEffect(() => {
    if (!isGuestOwner || !shareKey || keyFromUrl || !id) return;
    const url = new URL(window.location.href);
    url.searchParams.set("key", shareKey);
    window.history.replaceState(window.history.state, "", url.toString());
  }, [isGuestOwner, shareKey, keyFromUrl, id]);

  if (isLoading) {
    return (
      <Shell>
        <div className="flex justify-center py-16" role="status" aria-label="Loading">
          <div className="h-10 w-10 animate-spin rounded-full border-4 border-blue-600 border-t-transparent" />
        </div>
      </Shell>
    );
  }
  if (error instanceof ApiError && (error.status === 404 || error.status === 400)) {
    return <NotAvailable />;
  }
  if (error || !job || !id) {
    return (
      <Shell>
        <div className="rounded-2xl border border-slate-200 bg-white p-6">
          <h1 className="text-xl font-semibold text-slate-900">Couldn&apos;t load this analysis</h1>
          <p className="mt-2 text-sm text-slate-600">
            {error instanceof ApiError && error.status === 429
              ? "This page was refreshed too many times in a minute. It will work again shortly."
              : "The server did not answer. Check your connection and try again."}
          </p>
          <Button className="mt-4" onClick={() => refetch()}>
            Try again
          </Button>
        </div>
      </Shell>
    );
  }

  const isActive = job.status !== "complete" && job.status !== "error" && job.status !== "canceled";
  const filesGone = isJobExpired(job.createdAt) || job.filesExpired === true;
  const expiresOn = formatDay(job.expiresAt);
  // The share key stops working 7 days after the upload, for every job.
  const shareUrl =
    shareKey && !isJobExpired(job.createdAt)
      ? `${window.location.origin}/job/${id}?key=${encodeURIComponent(shareKey)}`
      : null;
  const fileLabel = job.fileName || "Your upload";
  const outliers = job.outliers ?? [];

  return (
    <Shell>
      <header>
        <p className="text-sm text-slate-500">
          <Link to="/" className="text-blue-700 hover:underline">
            Home
          </Link>{" "}
          / Analysis
        </p>
        <h1 className="mt-1 break-words text-2xl font-bold tracking-tight text-slate-900">{fileLabel}</h1>
        <p className="mt-1 text-sm text-slate-600">
          {methodLabel(job.modelType)}
          {job.modelType !== "chow_liu" && (job.modelPreset || job.modelPresetRequested) && (
            <> ({job.modelPreset || job.modelPresetRequested} preset)</>
          )}
          {job.fileSize ? ` · ${formatFileSize(job.fileSize)}` : ""}
        </p>
      </header>

      {job.access === "link" && (
        <p className="rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm text-slate-700">
          You&apos;re viewing a shared analysis. {expiresOn && `This link works until ${expiresOn}.`}
        </p>
      )}

      {isGuestOwner && !user && (
        <p className="rounded-lg border border-blue-200 bg-blue-50 px-4 py-3 text-sm text-slate-800">
          Saved in this browser{expiresOn && ` until ${expiresOn}`}.{" "}
          <Link to={signInHref} className="font-medium text-blue-700 hover:underline">
            Sign in or create an account
          </Link>{" "}
          to keep it and open it on other devices.
        </p>
      )}

      {isActive && (
        <section className="space-y-5 rounded-2xl border border-slate-200 bg-white p-5" aria-label="Progress">
          <StageIndicator currentStage={job.status} />
          <DualProgressBar
            stageProgress={job.stageProgress || deriveOverallProgress(job.status)}
            overallProgress={job.overallProgress || deriveOverallProgress(job.status)}
            stageName={job.status.charAt(0).toUpperCase() + job.status.slice(1)}
          />
          <JobMetadata
            startTime={parseDate(job.createdAt) ?? new Date()}
            estimatedDuration={job.modelType === "chow_liu" ? 10 * 1000 : 15 * 60 * 1000}
            fileName={fileLabel}
            fileSize={job.fileSize || 0}
          />
          {isOwner && (
            <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button variant="outline" size="sm">
                  Cancel this analysis
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>Cancel this analysis?</AlertDialogTitle>
                  <AlertDialogDescription>
                    It will stop and you won&apos;t get results. To run it again you will need to
                    upload the file again.
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>Keep running</AlertDialogCancel>
                  <AlertDialogAction onClick={() => cancelJob(id)}>Cancel analysis</AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          )}
        </section>
      )}

      {isActive && isOwner && config?.emailNotifications && (
        <EmailNotifyBox jobId={id} notifyState={job.notifyState} defaultEmail={user?.email} />
      )}

      {job.status === "error" &&
        (() => {
          // TASKS.md 2.3: surface the structured error code + heading
          // written by worker.mark_job_error. resolveJobError falls back to
          // a generic heading when the worker did not write a code.
          const { heading, message } = resolveJobError(job);
          return (
            <section role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4">
              <h2 className="font-semibold text-red-900">{heading}</h2>
              <p className="mt-1 text-sm text-red-800">{message}</p>
              {job.errorCode && <p className="mt-2 font-mono text-xs text-red-700">Error code: {job.errorCode}</p>}
              <div className="mt-3 flex flex-wrap gap-3">
                <Button asChild size="sm">
                  <Link to="/">Try another file</Link>
                </Button>
                {isOwner && !job.filesExpired && <DeleteJobDialog jobId={id} />}
              </div>
            </section>
          );
        })()}

      {job.status === "canceled" && (
        <section className="rounded-lg border border-slate-200 bg-white p-4">
          <h2 className="font-semibold text-slate-900">This analysis was canceled</h2>
          <div className="mt-3 flex flex-wrap gap-3">
            <Button asChild size="sm">
              <Link to="/">Analyze a file</Link>
            </Button>
            {isOwner && !job.filesExpired && <DeleteJobDialog jobId={id} />}
          </div>
        </section>
      )}

      {job.status === "complete" && (
        <>
          <ColumnSummary stats={job.stats} timeColumn={job.surveySignals?.timing?.column} />

          <div className="flex flex-wrap items-center gap-3">
            {filesGone ? (
              <p className="flex-1 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
                The uploaded file and the CSV export were deleted after 7 days.
              </p>
            ) : (
              <Button asChild>
                <a href={exportUrl(id, keyFromUrl)}>
                  <Download className="mr-2 h-4 w-4" aria-hidden />
                  Download results (CSV)
                </a>
              </Button>
            )}
            {/* Offered even past the nominal expiry: if scheduled deletion
                is late, the owner still needs a way to remove the files. */}
            {isOwner && !job.filesExpired && <DeleteJobDialog jobId={id} />}
            <Button asChild variant="outline">
              <Link to="/">Analyze another file</Link>
            </Button>
          </div>

          <SurveySignalsPanel signals={job.surveySignals} />

          {job.errorHistogram && (
            <ReconstructionErrorHistogram histogram={job.errorHistogram} modelType={job.modelType} />
          )}

          {outliers.length > 0 ? (
            <OutlierTable outliers={outliers} modelType={job.modelType} />
          ) : (
            <p className="rounded-lg border border-slate-200 bg-white p-4 text-sm text-slate-600">
              No rows stood out in this dataset.
            </p>
          )}
        </>
      )}

      {isOwner && shareUrl && (
        <section className="rounded-lg border border-slate-200 bg-white p-4" aria-label="Share">
          <ShareLink
            url={shareUrl}
            caption={
              job.status === "complete"
                ? `Anyone with this link can view these results${expiresOn ? ` until ${expiresOn}` : " for 7 days after the upload"}. They cannot delete anything.`
                : `Open this link later, on any device, to see the results${expiresOn ? ` (until ${expiresOn})` : ""}. Anyone you send it to can view them too.`
            }
          />
        </section>
      )}
    </Shell>
  );
}
