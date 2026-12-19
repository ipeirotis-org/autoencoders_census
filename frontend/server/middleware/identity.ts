/**
 * Request identity ("principal") for the open-access demo.
 *
 * The app no longer requires an account to upload data and view results.
 * Every job still needs an owner, so a request is attributed to one of:
 *
 *   - a signed-in user (`req.user`, populated by Passport), or
 *   - a guest: an anonymous visitor identified by a random id stored in the
 *     signed session cookie (`req.session.guestId`).
 *
 * Guest ids carry the `guest-` prefix so they can never collide with user
 * ids (UUID v4) and so ownership checks, storage paths
 * (`uploads/<principalId>/...`) and rate-limit keys work unchanged for both
 * kinds of principal. A guest's jobs live for the retention window and are
 * tied to that browser; signing in moves them to the account (see
 * `services/guestJobs.ts`).
 *
 * A guest id is only minted when a visitor actually starts an upload
 * (`ensurePrincipal`). Browsing the landing page or the sample datasets
 * never creates a session, so the Firestore session store is not written
 * for passive traffic.
 */

import { v4 as uuidv4 } from 'uuid';
import type { Request, Response, NextFunction } from 'express';

export const GUEST_ID_PREFIX = 'guest-';

/** Days a guest job (and a share link to any job) stays readable. */
export const JOB_RETENTION_DAYS = 7;
export const JOB_RETENTION_MS = JOB_RETENTION_DAYS * 24 * 60 * 60 * 1000;

/**
 * Guest sessions outlive the default 24-hour cookie so a visitor can come
 * back to their results for as long as the results exist.
 */
export const GUEST_SESSION_MAX_AGE_MS = JOB_RETENTION_MS;

export type PrincipalKind = 'user' | 'guest';

export interface Principal {
  id: string;
  kind: PrincipalKind;
  /** Account email; present for signed-in users only. */
  email?: string;
}

export function isGuestId(id: unknown): id is string {
  return typeof id === 'string' && id.startsWith(GUEST_ID_PREFIX);
}

/**
 * Resolve who is making the request without side effects.
 * Returns null for an anonymous visitor who has not started an upload yet.
 */
export function getPrincipal(req: Request): Principal | null {
  const user = (req as any).user;
  if (user && typeof user.id === 'string' && user.id.length > 0) {
    return { id: user.id, kind: 'user', email: user.email };
  }
  const guestId = (req as any).session?.guestId;
  if (isGuestId(guestId)) {
    return { id: guestId, kind: 'guest' };
  }
  return null;
}

/**
 * Middleware: guarantee the request has a principal, minting a guest
 * identity for anonymous visitors. Use on the routes that create work
 * (upload URL, start job); read routes should call `getPrincipal` instead
 * so they never create sessions.
 */
export function ensurePrincipal(req: Request, res: Response, next: NextFunction): void {
  const existing = getPrincipal(req);
  if (existing) {
    (req as any).principal = existing;
    next();
    return;
  }

  const session = (req as any).session;
  if (!session) {
    // express-session is not mounted. Guest identity lives in the session,
    // so failing closed here beats silently sharing one identity.
    res.status(500).json({ error: 'Session support is not configured' });
    return;
  }

  const guestId = `${GUEST_ID_PREFIX}${uuidv4()}`;
  session.guestId = guestId;
  if (session.cookie) {
    session.cookie.maxAge = GUEST_SESSION_MAX_AGE_MS;
  }
  (req as any).principal = { id: guestId, kind: 'guest' } satisfies Principal;
  next();
}
