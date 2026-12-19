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

/** Upper bound on jobs moved per sign-in; far above what the guest rate
 *  limits allow within one retention window. */
const MAX_CLAIMED_JOBS = 200;

/**
 * Re-assign every job owned by `guestId` to `userId`.
 *
 * Best effort: a failure is logged and reported as 0 so sign-in itself
 * never fails because of it. Returns the number of jobs moved.
 */
export async function claimGuestJobs(guestId: unknown, userId: string): Promise<number> {
  if (!isGuestId(guestId) || !userId) return 0;

  try {
    const snapshot = await firestore
      .collection('jobs')
      .where('userId', '==', guestId)
      .limit(MAX_CLAIMED_JOBS)
      .get();

    if (snapshot.empty) return 0;

    const batch = firestore.batch();
    snapshot.docs.forEach((doc) => {
      batch.update(doc.ref, {
        userId,
        ownerKind: 'user',
        claimedFromGuestAt: new Date(),
        // Account jobs are kept; drop the Firestore TTL marker set for guests.
        expireAt: FieldValue.delete(),
      });
    });
    await batch.commit();

    logger.info('Claimed guest jobs for account', {
      userId,
      guestId,
      count: snapshot.size,
    });
    return snapshot.size;
  } catch (error) {
    logger.warn('Failed to claim guest jobs', {
      userId,
      guestId,
      error: error instanceof Error ? error.message : String(error),
    });
    return 0;
  }
}
