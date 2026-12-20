/**
 * Tests for request identity (signed-in user vs guest session).
 */

import { describe, it, expect, jest } from '@jest/globals';
import {
  ensurePrincipal,
  getPrincipal,
  isGuestId,
  GUEST_ID_PREFIX,
  GUEST_SESSION_MAX_AGE_MS,
} from '../../middleware/identity';

function mockRes() {
  const res: any = {};
  res.status = jest.fn(() => res);
  res.json = jest.fn(() => res);
  return res;
}

describe('getPrincipal', () => {
  it('returns null for a visitor with no user and no guest id', () => {
    expect(getPrincipal({ session: { cookie: {} } } as any)).toBeNull();
    expect(getPrincipal({} as any)).toBeNull();
  });

  it('returns the signed-in user, ahead of any guest id on the session', () => {
    const req = {
      user: { id: 'user-1', email: 'a@b.co' },
      session: { guestId: 'guest-zzz' },
    } as any;
    expect(getPrincipal(req)).toEqual({ id: 'user-1', kind: 'user', email: 'a@b.co' });
  });

  it('returns the guest for a session with a guest id', () => {
    expect(getPrincipal({ session: { guestId: 'guest-abc' } } as any)).toEqual({
      id: 'guest-abc',
      kind: 'guest',
    });
  });

  it('ignores a session value that is not a guest id', () => {
    // A user id must never be usable as a guest id (and vice versa).
    expect(getPrincipal({ session: { guestId: 'user-1' } } as any)).toBeNull();
    expect(getPrincipal({ session: { guestId: 42 } } as any)).toBeNull();
  });
});

describe('ensurePrincipal', () => {
  it('mints a guest id, stores it on the session, and extends the cookie', () => {
    const req: any = { session: { cookie: { maxAge: 24 * 60 * 60 * 1000 } } };
    const next = jest.fn();

    ensurePrincipal(req, mockRes(), next);

    expect(next).toHaveBeenCalledTimes(1);
    expect(isGuestId(req.session.guestId)).toBe(true);
    expect(req.session.guestId.startsWith(GUEST_ID_PREFIX)).toBe(true);
    expect(req.session.cookie.maxAge).toBe(GUEST_SESSION_MAX_AGE_MS);
    expect(req.principal).toEqual({ id: req.session.guestId, kind: 'guest' });
  });

  it('mints distinct ids for distinct sessions', () => {
    const a: any = { session: { cookie: {} } };
    const b: any = { session: { cookie: {} } };
    ensurePrincipal(a, mockRes(), jest.fn());
    ensurePrincipal(b, mockRes(), jest.fn());
    expect(a.session.guestId).not.toBe(b.session.guestId);
  });

  it('keeps an existing guest id', () => {
    const req: any = { session: { cookie: {}, guestId: 'guest-keep' } };
    ensurePrincipal(req, mockRes(), jest.fn());
    expect(req.session.guestId).toBe('guest-keep');
    expect(req.principal).toEqual({ id: 'guest-keep', kind: 'guest' });
  });

  it('does not mint a guest id for a signed-in user', () => {
    const req: any = { user: { id: 'user-1' }, session: { cookie: {} } };
    ensurePrincipal(req, mockRes(), jest.fn());
    expect(req.session.guestId).toBeUndefined();
    expect(req.principal.kind).toBe('user');
  });

  it('fails closed when sessions are not configured', () => {
    const req: any = {};
    const res = mockRes();
    const next = jest.fn();

    ensurePrincipal(req, res, next);

    expect(next).not.toHaveBeenCalled();
    expect(res.status).toHaveBeenCalledWith(500);
  });
});
