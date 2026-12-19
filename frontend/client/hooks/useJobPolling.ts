import { useQuery } from '@tanstack/react-query';
import { ApiError, checkJobStatus, type PublicJob } from '@/utils/api';

/** HTTP status codes where continuing to poll is pointless. */
const NON_RETRIABLE_STATUSES = new Set([400, 401, 403, 404]);

function isFinal(error: unknown): boolean {
  return error instanceof ApiError && NON_RETRIABLE_STATUSES.has(error.status);
}

/**
 * Poll a job until it reaches a terminal state.
 *
 * `shareKey` is the `?key=` value from a shared link. Without it the
 * request is authorized by this browser's session or the signed-in account.
 */
export function useJobPolling(jobId: string | null, shareKey?: string | null) {
  return useQuery<PublicJob>({
    queryKey: ['jobStatus', jobId, shareKey ?? null],
    queryFn: () => {
      if (!jobId) {
        throw new Error('Job ID is required');
      }
      return checkJobStatus(jobId, shareKey);
    },
    enabled: !!jobId,
    // A 404 will not fix itself; retrying only delays the "not available"
    // page. Transient failures get the default few retries.
    retry: (failureCount, error) => !isFinal(error) && failureCount < 3,
    refetchInterval: (query) => {
      if (isFinal(query.state.error)) {
        return false;
      }

      const status = query.state.data?.status;

      // Terminal states - stop polling
      if (status === 'complete' || status === 'error' || status === 'canceled') {
        return false;
      }

      // Queued/processing - poll every 2 seconds
      return 2000;
    },
    // TanStack Query automatically stops on unmount (FE-08)
  });
}
