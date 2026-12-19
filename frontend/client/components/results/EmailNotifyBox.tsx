import { useState, type FormEvent } from "react";
import { Mail } from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ApiError, requestNotify } from "@/utils/api";

interface EmailNotifyBoxProps {
  jobId: string;
  /** `notifyState` from the job, when a request already exists. */
  notifyState?: string | null;
  /** Prefill for signed-in users. */
  defaultEmail?: string;
}

/**
 * "Email me when it's ready." Shown while a job is still running, so the
 * visitor can close the tab. One message is sent, with a link back to this
 * page, and the address is deleted afterwards.
 */
export function EmailNotifyBox({ jobId, notifyState, defaultEmail = "" }: EmailNotifyBoxProps) {
  const [email, setEmail] = useState(defaultEmail);
  const [submitting, setSubmitting] = useState(false);
  const [savedFor, setSavedFor] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const queryClient = useQueryClient();

  const alreadyRequested = notifyState === "pending" || notifyState === "sending";

  if (savedFor || alreadyRequested) {
    return (
      <div className="flex items-start gap-3 rounded-lg border border-slate-200 bg-white p-4" role="status">
        <Mail className="mt-0.5 h-5 w-5 shrink-0 text-slate-500" aria-hidden />
        <p className="text-sm text-slate-700">
          {savedFor ? (
            <>
              We&apos;ll send one email to <span className="font-medium">{savedFor}</span> when this
              finishes.
            </>
          ) : (
            <>We&apos;ll send one email when this finishes.</>
          )}{" "}
          You can close this tab.
        </p>
      </div>
    );
  }

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const address = email.trim();
    if (!/^\S+@\S+\.\S+$/.test(address)) {
      setError("Enter a valid email address.");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      await requestNotify(jobId, address);
      setSavedFor(address);
      queryClient.invalidateQueries({ queryKey: ["jobStatus", jobId] });
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        // Finished while the form was open: the results are about to render.
        queryClient.invalidateQueries({ queryKey: ["jobStatus", jobId] });
        setError("This analysis just finished, so no email is needed.");
      } else if (err instanceof ApiError && err.status === 429) {
        setError("Too many requests from this browser. Try again later.");
      } else {
        setError(err instanceof Error ? err.message : "Could not save the email address.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="rounded-lg border border-slate-200 bg-white p-4" noValidate>
      <label htmlFor="notify-email" className="flex items-center gap-2 text-sm font-medium text-slate-900">
        <Mail className="h-4 w-4 text-slate-500" aria-hidden />
        Email me when it&apos;s ready
      </label>
      <div className="mt-2 flex flex-col gap-2 sm:flex-row">
        <Input
          id="notify-email"
          type="email"
          autoComplete="email"
          placeholder="you@example.org"
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          disabled={submitting}
          aria-describedby="notify-email-help"
          aria-invalid={error ? true : undefined}
          className="sm:max-w-xs"
        />
        <Button type="submit" disabled={submitting}>
          {submitting ? "Saving..." : "Notify me"}
        </Button>
      </div>
      {error && (
        <p role="alert" className="mt-2 text-sm text-red-700">
          {error}
        </p>
      )}
      <p id="notify-email-help" className="mt-2 text-xs text-slate-500">
        One message with a link to this page. The address is deleted once it is sent, and no
        account is created.
      </p>
    </form>
  );
}
