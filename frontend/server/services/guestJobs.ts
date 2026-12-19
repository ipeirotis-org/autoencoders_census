/**
 * Move a guest's jobs into an account.
 *
 * A visitor can upload and view results without signing in; those jobs are
 * owned by the guest id in their session. When the same browser signs in or
 * signs up, the jobs are re-assigned to the account so they show up in the
 * account's history on any device, and they stop expiring with the guest
 * retention window.
 *
 * Signing in replaces the session (Passport's session-fixation defense), so
 * the guest id is gone from it once the account is logged in. A claim that
 * could not finish is therefore remembered on the new session
 * (`claimGuestJobsAtSignIn`) and finished by a later request
 * (`resumeGuestClaim`); otherwise the jobs left behind would belong to an
 * identity no browser holds any more.
 */

import type { Request, Response, NextFunction } from 'express';
import { FieldValue } from '@google-cloud/firestore';
import { firestore } from '../config/gcp-clients';
import { logger } from '../config/logger';
import { isGuestId } from '../middleware/identity';
import { isPastRetention } from '../utils/jobAccess';
import { scanOwnedJobs } from './jobQueries';

/** Firestore allows 500 writes per batch. */
const CLAIM_BATCH_SIZE = 400;

/** How often a claim that keeps failing is tried before it is dropped. */
export const MAX_CLAIM_ATTEMPTS = 10;

export interface GuestClaim {
  /** Jobs moved to the account by this call. */
  moved: number;
  /**
   * False when some of the guest's jobs may still be unclaimed: a read or a
   * write failed, or the scan stopped at its cap. Calling again continues
   * where this call stopped, because moved jobs no longer match the guest.
   */
  complete: boolean;
}

/** What a signed-in session remembers about a claim that did not finish. */
interface PendingGuestClaim {
  guestId: string;
  /** The account the claim belongs to; nobody else may finish it. */
  userId: string;
  attempts: number;
}

/**
 * Re-assign the jobs owned by `guestId` to `userId`.
 *
 * Every job of the guest that is still inside the retention window is
 * moved, however many there are. Jobs past the window are left alone: the
 * guest was told they stop being available after it, and signing in later
 * must not bring them back.
 *
 * Best effort: a failure is logged and sign-in itself never fails because
 * of it. Reports the number of jobs moved and whether any may be left.
 */
export async function claimGuestJobs(guestId: unknown, userId: string): Promise<GuestClaim> {
  if (!isGuestId(guestId) || !userId) return { moved: 0, complete: true };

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
    return { moved, complete: !truncated };
  } catch (error) {
    // Batches already committed stay moved; report those.
    logger.warn('Failed to claim guest jobs', {
      userId,
      guestId,
      moved,
      error: error instanceof Error ? error.message : String(error),
    });
    return { moved, complete: false };
  }
}

/**
 * Claim at sign-in or sign-up. Call it after `req.login`, with the guest id
 * read before it. When the claim does not finish, the guest id is kept on
 * the new session so that `resumeGuestClaim` can finish it.
 *
 * Returns the number of jobs moved now.
 */
export async function claimGuestJobsAtSignIn(
  req: Request,
  guestId: unknown,
  userId: string,
): Promise<number> {
  const { moved, complete } = await claimGuestJobs(guestId, userId);
  const session = (req as any).session;
  if (!complete && isGuestId(guestId) && session) {
    const pending: PendingGuestClaim = { guestId, userId, attempts: 1 };
    session.pendingGuestClaim = pending;
  }
  return moved;
}

/**
 * Finish a claim that an earlier request left unfinished. Does nothing, and
 * reads nothing, when the session holds no such claim. Never throws.
 */
export async function resumeGuestClaim(req: Request): Promise<void> {
  const session = (req as any).session;
  const pending: PendingGuestClaim | undefined = session?.pendingGuestClaim;
  if (!pending) return;

  const userId = (req as any).user?.id;
  if (typeof userId !== 'string' || userId.length === 0) return; // not signed in on this request

  if (!isGuestId(pending.guestId) || pending.userId !== userId) {
    // The claim belongs to another account, or is not a claim at all.
    delete session.pendingGuestClaim;
    return;
  }

  const { complete } = await claimGuestJobs(pending.guestId, userId);
  if (complete) {
    delete session.pendingGuestClaim;
    return;
  }

  const attempts = (Number(pending.attempts) || 0) + 1;
  if (attempts >= MAX_CLAIM_ATTEMPTS) {
    logger.warn('Giving up on claiming guest jobs', { userId, guestId: pending.guestId, attempts });
    delete session.pendingGuestClaim;
    return;
  }
  session.pendingGuestClaim = { ...pending, attempts } satisfies PendingGuestClaim;
}

/** Middleware form of `resumeGuestClaim` for routers that read jobs. */
export function resumeGuestClaimMiddleware(req: Request, _res: Response, next: NextFunction): void {
  if (!(req as any).session?.pendingGuestClaim) {
    next();
    return;
  }
  resumeGuestClaim(req).then(
    () => next(),
    () => next(),
  );
}
