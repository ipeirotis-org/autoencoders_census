/**
 * Reading all jobs that belong to one owner.
 *
 * "Give me this owner's newest jobs" would normally be an ordered query on
 * `createdAt`, which needs a composite index and misorders the documents
 * the legacy /api/upload path wrote with a string timestamp. A plain
 * `limit(n)` is not an alternative: without an explicit order Firestore
 * returns documents by id, so it would pick an arbitrary n, not the newest.
 *
 * Instead the owner's jobs are read in full, a page at a time, ordered by
 * document id with a cursor. Equality on one field ordered by document id is
 * served by the automatic single-field index. Callers pass the fields they
 * need, so the per-job result rows are never loaded, and sort in memory.
 */

import { FieldPath } from '@google-cloud/firestore';
import type { QueryDocumentSnapshot } from '@google-cloud/firestore';
import { firestore } from '../config/gcp-clients';

export const OWNED_JOBS_PAGE_SIZE = 500;

/**
 * Safety valve on documents read per call. The upload rate limit allows a
 * principal 480 jobs a day, so reaching this takes more than ten days of
 * uploading at the limit without pause.
 */
export const MAX_OWNED_JOBS_SCANNED = 5000;

export interface OwnedJobsScan {
  docs: QueryDocumentSnapshot[];
  /** True when the owner has more jobs than `maxDocs` and some were not read. */
  truncated: boolean;
}

export async function scanOwnedJobs(
  ownerId: string,
  fields: readonly string[],
  options: { pageSize?: number; maxDocs?: number } = {},
): Promise<OwnedJobsScan> {
  const pageSize = options.pageSize ?? OWNED_JOBS_PAGE_SIZE;
  const maxDocs = options.maxDocs ?? MAX_OWNED_JOBS_SCANNED;

  const docs: QueryDocumentSnapshot[] = [];
  let cursor: QueryDocumentSnapshot | undefined;

  for (;;) {
    let query = firestore
      .collection('jobs')
      .where('userId', '==', ownerId)
      .select(...fields)
      .orderBy(FieldPath.documentId())
      .limit(pageSize);
    if (cursor) query = query.startAfter(cursor);

    const page = await query.get();
    docs.push(...page.docs);

    if (page.docs.length < pageSize) return { docs, truncated: false };
    if (docs.length >= maxDocs) return { docs, truncated: true };
    cursor = page.docs[page.docs.length - 1];
  }
}
