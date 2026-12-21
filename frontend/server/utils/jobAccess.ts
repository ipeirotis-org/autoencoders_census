/**
 * Job access rules and API serialization.
 *
 * Who may read a job:
 *   - its owner (signed-in user or guest session), or
 *   - anyone presenting the job's share key (`?key=...`), a random secret
 *     minted at start-job. Share keys make results reachable from an email
 *     notification or another device without an account.
 *
 * Only the owner may cancel a job, delete its files, or request an email
 * notification.
 *
 * Retention: a guest-owned job, and share-key access to any job, expires
 * JOB_RETENTION_DAYS after creation. Jobs owned by an account stay readable
 * by that account.
 *
 * Job documents hold internal fields (owner id, storage path, share key,
 * notification address, worker claim metadata). API responses go through
 * `toPublicJob` / `toJobSummary`, which copy an explicit allowlist, so a
 * share-link viewer can never read them.
 */

import crypto from 'crypto';
import type { Request } from 'express';
import { isGuestId, JOB_RETENTION_MS, type Principal } from '../middleware/identity';

export type JobAccess = 'owner' | 'link';

const SHARE_KEY_PATTERN = /^[A-Za-z0-9_-]{16,128}$/;

/** 192 bits of randomness, URL-safe. */
export function generateShareToken(): string {
  return crypto.randomBytes(24).toString('base64url');
}

/** Read and shape-check the share key from `?key=`. */
export function shareKeyFromRequest(req: Request): string | null {
  const raw = req.query?.key;
  if (typeof raw !== 'string' || !SHARE_KEY_PATTERN.test(raw)) return null;
  return raw;
}

function constantTimeEquals(a: string, b: string): boolean {
  const bufA = Buffer.from(a);
  const bufB = Buffer.from(b);
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

/**
 * Normalize the `createdAt` stored on a job document. start-job writes a
 * Firestore Timestamp; the legacy /api/upload path wrote an ISO string.
 */
export function jobCreatedAt(job: Record<string, any> | undefined): Date | null {
  const value = job?.createdAt;
  if (value == null) return null;
  let date: Date;
  if (typeof value.toDate === 'function') {
    date = value.toDate();
  } else if (typeof value._seconds === 'number') {
    date = new Date(value._seconds * 1000);
  } else {
    date = new Date(value);
  }
  return date instanceof Date && !Number.isNaN(date.getTime()) ? date : null;
}

/**
 * True when the job is past the retention window. A missing or unparseable
 * timestamp counts as expired (fail closed), matching the export route.
 */
export function isPastRetention(job: Record<string, any>, now: Date = new Date()): boolean {
  const created = jobCreatedAt(job);
  if (!created) return true;
  return now.getTime() - created.getTime() > JOB_RETENTION_MS;
}

function isGuestOwned(job: Record<string, any>): boolean {
  return isGuestId(job.userId);
}

/**
 * Decide how (if at all) the caller may read this job.
 * Returns null when access is denied or has expired; callers should answer
 * 404 in that case so job ids cannot be probed.
 */
export function resolveJobAccess(
  principal: Principal | null,
  job: Record<string, any> | undefined,
  shareKey: string | null,
  now: Date = new Date(),
): JobAccess | null {
  if (!job) return null;

  if (principal && typeof job.userId === 'string' && job.userId === principal.id) {
    if (principal.kind === 'guest' && isPastRetention(job, now)) return null;
    return 'owner';
  }

  if (
    shareKey &&
    typeof job.shareToken === 'string' &&
    job.shareToken.length > 0 &&
    constantTimeEquals(shareKey, job.shareToken)
  ) {
    return isPastRetention(job, now) ? null : 'link';
  }

  return null;
}

function expiresAt(job: Record<string, any>): string | null {
  const created = jobCreatedAt(job);
  return created ? new Date(created.getTime() + JOB_RETENTION_MS).toISOString() : null;
}

function toIso(value: any): string | null {
  return jobCreatedAt({ createdAt: value })?.toISOString() ?? null;
}

/** Fields copied verbatim to every viewer. */
const PUBLIC_FIELDS = [
  'status',
  'fileName',
  'fileSize',
  'modelType',
  'modelPreset',
  'modelPresetRequested',
  'stats',
  'outliers',
  'errorHistogram',
  'error',
  'errorCode',
  'errorType',
  'filesExpired',
  'stageProgress',
  'overallProgress',
] as const;

/**
 * Shape a job document for the status endpoint.
 *
 * Owners additionally receive the share key (so the UI can offer "copy
 * link") and the notification state. The notification address itself is
 * never returned.
 */
export function toPublicJob(
  id: string,
  job: Record<string, any>,
  access: JobAccess,
): Record<string, unknown> {
  const out: Record<string, unknown> = { jobId: id };
  for (const field of PUBLIC_FIELDS) {
    if (job[field] !== undefined) out[field] = job[field];
  }
  // Only expose the worker's finished diagnostics, never the raw request.
  if (job.status === 'complete' && job.surveySignals != null) {
    out.surveySignals = job.surveySignals;
  }
  out.createdAt = toIso(job.createdAt);
  out.processedAt = toIso(job.processedAt);
  out.access = access;
  out.ownerKind = isGuestOwned(job) ? 'guest' : 'user';
  // Guest jobs disappear at the retention cutoff; account jobs do not, so
  // only advertise an expiry where one applies to this viewer.
  out.expiresAt = isGuestOwned(job) || access === 'link' ? expiresAt(job) : null;

  if (access === 'owner') {
    if (typeof job.shareToken === 'string' && job.shareToken.length > 0) {
      out.shareKey = job.shareToken;
    }
    out.notifyState = typeof job.notifyState === 'string' ? job.notifyState : null;
  }
  return out;
}

/** Light row for the "your analyses" list (no stats, no outlier rows). */
export function toJobSummary(id: string, job: Record<string, any>): Record<string, unknown> {
  return {
    jobId: id,
    status: job.status ?? 'queued',
    fileName: job.fileName ?? null,
    fileSize: job.fileSize ?? null,
    modelType: job.modelType ?? 'autoencoder',
    createdAt: toIso(job.createdAt),
    expiresAt: isGuestOwned(job) ? expiresAt(job) : null,
    filesExpired: Boolean(job.filesExpired),
  };
}

/** Fields `toJobSummary` reads; passed to Firestore `select()` so the list
 *  query never loads the per-job outlier rows. */
export const JOB_SUMMARY_FIELDS = [
  'status',
  'fileName',
  'fileSize',
  'modelType',
  'createdAt',
  'filesExpired',
  'userId',
] as const;

/**
 * Display-only file name: strip any path, control characters, and cap the
 * length. Storage paths never use this value.
 */
export function sanitizeDisplayFileName(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const base = value.split(/[\\/]/).pop() ?? '';
  // eslint-disable-next-line no-control-regex
  const cleaned = base.replace(/[\u0000-\u001f\u007f]/g, '').trim().slice(0, 200);
  return cleaned.length > 0 ? cleaned : null;
}
