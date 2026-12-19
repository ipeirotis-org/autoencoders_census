/**
 * Tests for moving a guest's jobs into an account at sign-in.
 */

import { describe, it, expect, jest, beforeEach } from '@jest/globals';

type AnyFn = (...args: any[]) => any;

const DAY_MS = 24 * 60 * 60 * 1000;

// ---- In-memory Firestore stand-in -----------------------------------------
//
// Mirrors what the claim relies on: equality filter on the owner, results
// ordered by document id, `limit` truncating that order and `startAfter`
// resuming past a cursor document.

const jobs = new Map<string, Record<string, any>>();
const mockWhere = jest.fn<AnyFn>();
const committedBatches: Array<Array<{ id: string; patch: Record<string, any> }>> = [];
let failCommitNumber: number | null = null;
let failReads = false;

function snapshot(id: string) {
  return { id, ref: { id }, data: () => ({ ...jobs.get(id) }) };
}

function query(field: string, value: unknown, limit?: number, after?: string) {
  const q: any = {
    select: () => q,
    orderBy: () => q,
    limit: (n: number) => query(field, value, n, after),
    startAfter: (cursor: { id: string }) => query(field, value, limit, cursor.id),
    get: async () => {
      if (failReads) throw new Error('unavailable');
      let ids = [...jobs.entries()]
        .filter(([, data]) => data[field] === value)
        .map(([id]) => id)
        .sort();
      if (after !== undefined) ids = ids.filter((id) => id > after);
      if (limit !== undefined) ids = ids.slice(0, limit);
      const docs = ids.map(snapshot);
      return { docs, empty: docs.length === 0, size: docs.length };
    },
  };
  return q;
}

jest.unstable_mockModule('../../config/gcp-clients', () => ({
  storage: {},
  pubsub: {},
  firestore: {
    collection: jest.fn(() => ({
      where: (field: string, op: string, value: unknown) => {
        mockWhere(field, op, value);
        return query(field, value);
      },
    })),
    batch: () => {
      const writes: Array<{ id: string; patch: Record<string, any> }> = [];
      return {
        update: (ref: { id: string }, patch: Record<string, any>) => writes.push({ id: ref.id, patch }),
        commit: async () => {
          if (failCommitNumber !== null && committedBatches.length + 1 === failCommitNumber) {
            throw new Error('unavailable');
          }
          committedBatches.push(writes);
          // Applying the write takes the job out of the guest's result set,
          // as it does in Firestore.
          for (const { id, patch } of writes) {
            jobs.set(id, { ...jobs.get(id), userId: patch.userId, ownerKind: patch.ownerKind });
          }
        },
      };
    },
  },
}));

jest.unstable_mockModule('../../config/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn() },
}));

function seedGuestJob(id: string, ageDays = 0, owner = 'guest-abc') {
  jobs.set(id, {
    userId: owner,
    ownerKind: 'guest',
    createdAt: new Date(Date.now() - ageDays * DAY_MS),
  });
}

const allWrites = () => committedBatches.flat();

describe('claimGuestJobs', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jobs.clear();
    committedBatches.length = 0;
    failCommitNumber = null;
    failReads = false;
  });

  it('re-assigns every job of the guest to the account and clears the guest expiry', async () => {
    seedGuestJob('job-1');
    seedGuestJob('job-2', 3);
    seedGuestJob('job-other', 0, 'guest-someone-else');
    const { claimGuestJobs } = await import('../../services/guestJobs');

    const claim = await claimGuestJobs('guest-abc', 'user-1');

    expect(claim).toEqual({ moved: 2, complete: true });
    expect(mockWhere).toHaveBeenCalledWith('userId', '==', 'guest-abc');
    expect(allWrites().map((w) => w.id)).toEqual(['job-1', 'job-2']);
    const { patch } = allWrites()[0];
    expect(patch.userId).toBe('user-1');
    expect(patch.ownerKind).toBe('user');
    expect(patch).toHaveProperty('expireAt'); // FieldValue.delete() sentinel
    expect(committedBatches).toHaveLength(1);
    expect(jobs.get('job-other')!.userId).toBe('guest-someone-else');
  });

  it('does nothing when the browser never uploaded as a guest', async () => {
    const { claimGuestJobs } = await import('../../services/guestJobs');

    expect(await claimGuestJobs(undefined, 'user-1')).toEqual({ moved: 0, complete: true });
    // no jobs found
    expect(await claimGuestJobs('guest-abc', 'user-1')).toEqual({ moved: 0, complete: true });
    expect(committedBatches).toHaveLength(0);
  });

  it("never treats another account's id as a guest id", async () => {
    seedGuestJob('job-1', 0, 'user-victim');
    const { claimGuestJobs } = await import('../../services/guestJobs');

    // A session value without the guest prefix must not be queried at all;
    // otherwise a crafted value could move a real user's jobs.
    expect(await claimGuestJobs('user-victim', 'user-1')).toEqual({ moved: 0, complete: true });
    expect(mockWhere).not.toHaveBeenCalled();
    expect(jobs.get('job-1')!.userId).toBe('user-victim');
  });

  it('moves all of a guest\'s jobs, however many, in several batches', async () => {
    for (let i = 0; i < 1234; i += 1) seedGuestJob(`job-${String(i).padStart(5, '0')}`);
    const { claimGuestJobs } = await import('../../services/guestJobs');

    const claim = await claimGuestJobs('guest-abc', 'user-1');

    expect(claim).toEqual({ moved: 1234, complete: true });
    expect([...jobs.values()].every((job) => job.userId === 'user-1')).toBe(true);
    // Firestore rejects a batch of more than 500 writes.
    expect(committedBatches.every((batch) => batch.length <= 500)).toBe(true);
    expect(new Set(allWrites().map((w) => w.id)).size).toBe(1234);
  });

  it('leaves jobs past the retention window with the guest', async () => {
    seedGuestJob('job-live', 6);
    seedGuestJob('job-expired', 8);
    const { claimGuestJobs } = await import('../../services/guestJobs');

    const claim = await claimGuestJobs('guest-abc', 'user-1');

    expect(claim).toEqual({ moved: 1, complete: true });
    expect(jobs.get('job-live')!.userId).toBe('user-1');
    expect(jobs.get('job-expired')!.userId).toBe('guest-abc');
  });

  it('finds a live job that sorts after a full page of expired ones', async () => {
    for (let i = 0; i < 700; i += 1) seedGuestJob(`a-${String(i).padStart(5, '0')}`, 9);
    seedGuestJob('z-live');
    const { claimGuestJobs } = await import('../../services/guestJobs');

    expect(await claimGuestJobs('guest-abc', 'user-1')).toEqual({ moved: 1, complete: true });
    expect(jobs.get('z-live')!.userId).toBe('user-1');
  });

  it('reports an unfinished claim instead of throwing when Firestore fails', async () => {
    seedGuestJob('job-1');
    failCommitNumber = 1;
    const { claimGuestJobs } = await import('../../services/guestJobs');

    await expect(claimGuestJobs('guest-abc', 'user-1')).resolves.toEqual({ moved: 0, complete: false });
    expect(jobs.get('job-1')!.userId).toBe('guest-abc');
  });

  it('reports an unfinished claim when the read fails', async () => {
    seedGuestJob('job-1');
    failReads = true;
    const { claimGuestJobs } = await import('../../services/guestJobs');

    await expect(claimGuestJobs('guest-abc', 'user-1')).resolves.toEqual({ moved: 0, complete: false });
  });

  it('reports the jobs already moved when a later batch fails', async () => {
    for (let i = 0; i < 900; i += 1) seedGuestJob(`job-${String(i).padStart(5, '0')}`);
    failCommitNumber = 2;
    const { claimGuestJobs } = await import('../../services/guestJobs');

    const claim = await claimGuestJobs('guest-abc', 'user-1');

    expect(claim).toEqual({ moved: 400, complete: false });
    expect([...jobs.values()].filter((job) => job.userId === 'user-1')).toHaveLength(400);
  });

  it('continues where a failed claim stopped when called again', async () => {
    for (let i = 0; i < 900; i += 1) seedGuestJob(`job-${String(i).padStart(5, '0')}`);
    failCommitNumber = 2;
    const { claimGuestJobs } = await import('../../services/guestJobs');
    await claimGuestJobs('guest-abc', 'user-1');

    failCommitNumber = null;
    const second = await claimGuestJobs('guest-abc', 'user-1');

    expect(second).toEqual({ moved: 500, complete: true });
    expect([...jobs.values()].every((job) => job.userId === 'user-1')).toBe(true);
  });
});

// Signing in replaces the session, so a claim that could not finish has to be
// carried on the new one, or the jobs left behind belong to nobody's browser.
describe('a claim that sign-in could not finish', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jobs.clear();
    committedBatches.length = 0;
    failCommitNumber = null;
    failReads = false;
  });

  const signedIn = (userId: string, session: Record<string, any> = {}) =>
    ({ user: { id: userId }, session }) as any;

  it('is not remembered when the claim finished', async () => {
    seedGuestJob('job-1');
    const { claimGuestJobsAtSignIn } = await import('../../services/guestJobs');
    const req = signedIn('user-1');

    expect(await claimGuestJobsAtSignIn(req, 'guest-abc', 'user-1')).toBe(1);
    expect(req.session.pendingGuestClaim).toBeUndefined();
  });

  it('is not remembered for a browser that never uploaded as a guest', async () => {
    failReads = true;
    const { claimGuestJobsAtSignIn } = await import('../../services/guestJobs');
    const req = signedIn('user-1');

    expect(await claimGuestJobsAtSignIn(req, undefined, 'user-1')).toBe(0);
    expect(req.session.pendingGuestClaim).toBeUndefined();
  });

  it('is remembered on the session and finished by a later request', async () => {
    seedGuestJob('job-1');
    seedGuestJob('job-2');
    failCommitNumber = 1;
    const { claimGuestJobsAtSignIn, resumeGuestClaim } = await import('../../services/guestJobs');
    const req = signedIn('user-1');

    expect(await claimGuestJobsAtSignIn(req, 'guest-abc', 'user-1')).toBe(0);
    expect(req.session.pendingGuestClaim).toEqual({ guestId: 'guest-abc', userId: 'user-1', attempts: 1 });

    failCommitNumber = null;
    await resumeGuestClaim(req);

    expect(jobs.get('job-1')!.userId).toBe('user-1');
    expect(jobs.get('job-2')!.userId).toBe('user-1');
    expect(req.session.pendingGuestClaim).toBeUndefined();
  });

  it('stays remembered while it keeps failing, then is dropped', async () => {
    seedGuestJob('job-1');
    failReads = true;
    const { claimGuestJobsAtSignIn, resumeGuestClaim, MAX_CLAIM_ATTEMPTS } = await import(
      '../../services/guestJobs'
    );
    const req = signedIn('user-1');
    await claimGuestJobsAtSignIn(req, 'guest-abc', 'user-1');

    await resumeGuestClaim(req);
    expect(req.session.pendingGuestClaim).toMatchObject({ guestId: 'guest-abc', attempts: 2 });

    for (let attempt = 3; attempt <= MAX_CLAIM_ATTEMPTS; attempt += 1) await resumeGuestClaim(req);
    expect(req.session.pendingGuestClaim).toBeUndefined();
    expect(jobs.get('job-1')!.userId).toBe('guest-abc');
  });

  it('is never finished for a different account', async () => {
    seedGuestJob('job-1');
    const { resumeGuestClaim } = await import('../../services/guestJobs');
    const req = signedIn('user-2', {
      pendingGuestClaim: { guestId: 'guest-abc', userId: 'user-1', attempts: 1 },
    });

    await resumeGuestClaim(req);

    expect(jobs.get('job-1')!.userId).toBe('guest-abc');
    expect(mockWhere).not.toHaveBeenCalled();
    expect(req.session.pendingGuestClaim).toBeUndefined();
  });

  it('waits when the request is not signed in', async () => {
    seedGuestJob('job-1');
    const { resumeGuestClaim } = await import('../../services/guestJobs');
    const pending = { guestId: 'guest-abc', userId: 'user-1', attempts: 1 };
    const req = { session: { pendingGuestClaim: pending } } as any;

    await resumeGuestClaim(req);

    expect(mockWhere).not.toHaveBeenCalled();
    expect(req.session.pendingGuestClaim).toEqual(pending);
  });

  it('never moves the jobs of an id that is not a guest id', async () => {
    seedGuestJob('job-1', 0, 'user-victim');
    const { resumeGuestClaim } = await import('../../services/guestJobs');
    const req = signedIn('user-1', {
      pendingGuestClaim: { guestId: 'user-victim', userId: 'user-1', attempts: 1 },
    });

    await resumeGuestClaim(req);

    expect(jobs.get('job-1')!.userId).toBe('user-victim');
    expect(mockWhere).not.toHaveBeenCalled();
    expect(req.session.pendingGuestClaim).toBeUndefined();
  });

  it('as middleware, reads nothing for a request with no unfinished claim', async () => {
    const { resumeGuestClaimMiddleware } = await import('../../services/guestJobs');
    const next = jest.fn();

    resumeGuestClaimMiddleware(signedIn('user-1'), {} as any, next);
    resumeGuestClaimMiddleware({} as any, {} as any, next);

    expect(next).toHaveBeenCalledTimes(2);
    expect(mockWhere).not.toHaveBeenCalled();
  });

  it('as middleware, finishes the claim before the route runs', async () => {
    seedGuestJob('job-1');
    const { resumeGuestClaimMiddleware } = await import('../../services/guestJobs');
    const req = signedIn('user-1', {
      pendingGuestClaim: { guestId: 'guest-abc', userId: 'user-1', attempts: 1 },
    });

    const ownerWhenRouteRan = await new Promise((resolve) => {
      resumeGuestClaimMiddleware(req, {} as any, () => resolve(jobs.get('job-1')!.userId));
    });

    expect(ownerWhenRouteRan).toBe('user-1');
  });
});
