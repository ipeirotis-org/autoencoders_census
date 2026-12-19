/**
 * Tests for moving a guest's jobs into an account at sign-in.
 */

import { describe, it, expect, jest, beforeEach } from '@jest/globals';

type AnyFn = (...args: any[]) => any;

const mockWhere = jest.fn<AnyFn>();
const mockBatchUpdate = jest.fn<AnyFn>();
const mockBatchCommit = jest.fn<AnyFn>();
let queryDocs: Array<{ ref: { id: string } }> = [];

jest.unstable_mockModule('../../config/gcp-clients', () => ({
  storage: {},
  pubsub: {},
  firestore: {
    collection: jest.fn(() => ({
      where: (...args: any[]) => {
        mockWhere(...args);
        return {
          limit: () => ({
            get: async () => ({ docs: queryDocs, empty: queryDocs.length === 0, size: queryDocs.length }),
          }),
        };
      },
    })),
    batch: () => ({ update: mockBatchUpdate, commit: mockBatchCommit }),
  },
}));

jest.unstable_mockModule('../../config/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn() },
}));

describe('claimGuestJobs', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    queryDocs = [];
    mockBatchCommit.mockResolvedValue(undefined);
  });

  it("re-assigns every job of the guest to the account and clears the guest expiry", async () => {
    queryDocs = [{ ref: { id: 'job-1' } }, { ref: { id: 'job-2' } }];
    const { claimGuestJobs } = await import('../../services/guestJobs');

    const moved = await claimGuestJobs('guest-abc', 'user-1');

    expect(moved).toBe(2);
    expect(mockWhere).toHaveBeenCalledWith('userId', '==', 'guest-abc');
    expect(mockBatchUpdate).toHaveBeenCalledTimes(2);
    const [ref, patch] = mockBatchUpdate.mock.calls[0];
    expect(ref).toEqual({ id: 'job-1' });
    expect(patch.userId).toBe('user-1');
    expect(patch.ownerKind).toBe('user');
    expect(patch).toHaveProperty('expireAt'); // FieldValue.delete() sentinel
    expect(mockBatchCommit).toHaveBeenCalledTimes(1);
  });

  it('does nothing when the browser never uploaded as a guest', async () => {
    const { claimGuestJobs } = await import('../../services/guestJobs');

    expect(await claimGuestJobs(undefined, 'user-1')).toBe(0);
    expect(await claimGuestJobs('guest-abc', 'user-1')).toBe(0); // no jobs found
    expect(mockBatchCommit).not.toHaveBeenCalled();
  });

  it("never treats another account's id as a guest id", async () => {
    queryDocs = [{ ref: { id: 'job-1' } }];
    const { claimGuestJobs } = await import('../../services/guestJobs');

    // A session value without the guest prefix must not be queried at all;
    // otherwise a crafted value could move a real user's jobs.
    expect(await claimGuestJobs('user-victim', 'user-1')).toBe(0);
    expect(mockWhere).not.toHaveBeenCalled();
  });

  it('reports zero instead of throwing when Firestore fails', async () => {
    queryDocs = [{ ref: { id: 'job-1' } }];
    mockBatchCommit.mockRejectedValue(new Error('unavailable'));
    const { claimGuestJobs } = await import('../../services/guestJobs');

    await expect(claimGuestJobs('guest-abc', 'user-1')).resolves.toBe(0);
  });
});
