/**
 * Move a guest's jobs into an account.
 *
 * A visitor can upload and view results without signing in; those jobs are
 * owned by the guest id in their session. When the same browser signs in or
 * signs up, the jobs are re-assigned to the account so they show up in the
 * account's history on any device, and they stop expiring with the guest
 * retention window.
 */

import { FieldValue } from '@google-cloud/firestore';
import { firestore } from '../config/gcp-clients';
import { logger } from '../config/logger';
import { isGuestId } from '../middleware/identity';
import { isPastRetention } from '../utils/jobAccess';
import { scanOwnedJobs } from './jobQueries';

/** Firestore allows 500 writes per batch. */
const CLAIM_BATCH_SIZE = 400;

/**
 * Re-assign the jobs owned by `guestId` to `userId`.
 *
 * Every job of the guest that is still inside the retention window is
 * moved, however many there are. Jobs past the window are left alone: the
 * guest was told they stop being available after it, and signing in later
 * must not bring them back.
 *
 * Best effort: a failure is logged and sign-in itself never fails because
 * of it. Returns the number of jobs moved.
 */
export async function claimGuestJobs(guestId: unknown, userId: string): Promise<number> {
  if (!isGuestId(guestId) || !userId) return 0;

  let moved = 0;
  try {
    const { docs, truncated } = await scanOwnedJobs(guestId, ['createdAt']);
    const now = new Date();
    const live = docs.filter((doc) => !isPastRetention(doc.data() || {}, now));
    if (truncated) {
      logger.warn('Guest job scan hit its cap; some jobs were not claimed', {
        userId,
        guestId,
        scanned: docs.length,
      });
    }

    for (let start = 0; start < live.length; start += CLAIM_BATCH_SIZE) {
      const chunk = live.slice(start, start + CLAIM_BATCH_SIZE);
      const batch = firestore.batch();
      chunk.forEach((doc) => {
        batch.update(doc.ref, {
          userId,
          ownerKind: 'user',
          claimedFromGuestAt: now,
          // Account jobs are kept; drop the Firestore TTL marker set for guests.
          expireAt: FieldValue.delete(),
        });
      });
      await batch.commit();
      moved += chunk.length;
    }

    if (moved > 0) {
      logger.info('Claimed guest jobs for account', { userId, guestId, count: moved });
    }
    return moved;
  } catch (error) {
    // Batches already committed stay moved; report those.
    logger.warn('Failed to claim guest jobs', {
      userId,
      guestId,
      moved,
      error: error instanceof Error ? error.message : String(error),
    });
    return moved;
  }
}
