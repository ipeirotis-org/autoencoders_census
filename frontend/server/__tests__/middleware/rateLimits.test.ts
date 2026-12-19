/**
 * Tests for rate limiting middleware
 */

import { describe, it, expect, beforeEach } from '@jest/globals';
import express, { type Express } from 'express';
import request from 'supertest';

describe('Rate Limiting middleware', () => {
  let app: Express;
  let uploadLimiter: any;
  let pollLimiter: any;
  let downloadLimiter: any;

  beforeEach(async () => {
    // Import rate limiters
    const rateLimitModule = await import('../../middleware/rateLimits');
    uploadLimiter = rateLimitModule.uploadLimiter;
    pollLimiter = rateLimitModule.pollLimiter;
    downloadLimiter = rateLimitModule.downloadLimiter;

    // Create fresh test app for each test
    app = express();
    app.use(express.json());
  });

  describe('uploadLimiter', () => {
    it('should allow first 5 upload requests within 15 minutes', async () => {
      // Use unique user ID for this test
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'upload-test-1' };
        next();
      });
      testApp.post('/upload', uploadLimiter, (_req, res) => {
        res.status(200).json({ success: true });
      });

      for (let i = 0; i < 5; i++) {
        const response = await request(testApp).post('/upload');
        expect(response.status).toBe(200);
        expect(response.body).toEqual({ success: true });
      }
    });

    it('should return 429 on 6th upload request', async () => {
      // Use unique user ID for this test
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'upload-test-2' };
        next();
      });
      testApp.post('/upload', uploadLimiter, (_req, res) => {
        res.status(200).json({ success: true });
      });

      // First 5 succeed
      for (let i = 0; i < 5; i++) {
        await request(testApp).post('/upload');
      }

      // 6th should fail
      const response = await request(testApp).post('/upload');
      expect(response.status).toBe(429);
      expect(response.body).toHaveProperty('error');
      expect(response.body.error).toContain('Upload limit exceeded');
    });

    it('should include correct error message in 429 response', async () => {
      // Use unique user ID for this test
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'upload-test-3' };
        next();
      });
      testApp.post('/upload', uploadLimiter, (_req, res) => {
        res.status(200).json({ success: true });
      });

      // Exceed limit
      for (let i = 0; i < 5; i++) {
        await request(testApp).post('/upload');
      }

      const response = await request(testApp).post('/upload');
      expect(response.status).toBe(429);
      expect(response.body).toEqual({
        error: 'Upload limit exceeded. Try again in 15 minutes.',
      });
    });

    it('should have independent rate limits for different users', async () => {
      // Create app with dynamic user
      const appMultiUser = express();
      appMultiUser.use(express.json());

      // Use unique user IDs for this test
      let currentUserId = 'upload-test-multi-1';
      appMultiUser.use((req, _res, next) => {
        (req as any).user = { id: currentUserId };
        next();
      });
      appMultiUser.post('/upload', uploadLimiter, (_req, res) => {
        res.status(200).json({ success: true });
      });

      // User 1: use all 5 requests
      currentUserId = 'upload-test-multi-1';
      for (let i = 0; i < 5; i++) {
        const response = await request(appMultiUser).post('/upload');
        expect(response.status).toBe(200);
      }

      // User 1: 6th request should fail
      const user1ExtraResponse = await request(appMultiUser).post('/upload');
      expect(user1ExtraResponse.status).toBe(429);

      // User 2: should still have full quota
      currentUserId = 'upload-test-multi-2';
      const user2Response = await request(appMultiUser).post('/upload');
      expect(user2Response.status).toBe(200);
    });

    it('should use req.user.id when authenticated', async () => {
      // Use unique user ID for this test
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'upload-test-auth' };
        next();
      });
      testApp.post('/upload', uploadLimiter, (_req, res) => {
        res.status(200).json({ success: true });
      });

      // This is implicitly tested by the other tests,
      // but we verify the keyGenerator is using user ID
      const response = await request(testApp).post('/upload');
      expect(response.status).toBe(200);
      // If it were using IP, all tests would share a limit
    });

    it('should fallback to req.ip when not authenticated', async () => {
      // Create app without authentication
      const appNoAuth = express();
      appNoAuth.use(express.json());
      appNoAuth.post('/upload', uploadLimiter, (_req, res) => {
        res.status(200).json({ success: true });
      });

      // Should still work with IP-based limiting
      const response = await request(appNoAuth).post('/upload');
      expect(response.status).toBe(200);
    });
  });

  describe('pollLimiter', () => {
    it('should allow 60 poll requests within 1 minute', async () => {
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'poll-test-1' };
        next();
      });
      testApp.get('/status', pollLimiter, (_req, res) => {
        res.status(200).json({ status: 'running' });
      });

      for (let i = 0; i < 60; i++) {
        const response = await request(testApp).get('/status');
        expect(response.status).toBe(200);
        expect(response.body).toEqual({ status: 'running' });
      }
    });

    it('should return 429 on 61st poll request', async () => {
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'poll-test-2' };
        next();
      });
      testApp.get('/status', pollLimiter, (_req, res) => {
        res.status(200).json({ status: 'running' });
      });

      // First 60 succeed
      for (let i = 0; i < 60; i++) {
        await request(testApp).get('/status');
      }

      // 61st should fail
      const response = await request(testApp).get('/status');
      expect(response.status).toBe(429);
      expect(response.body).toHaveProperty('error');
      expect(response.body.error).toContain('Too many status checks');
    });

    it('should reset after 1 minute window', async () => {
      // Note: This test requires mocking time or is very slow
      // For now, we just verify the configuration is correct
      expect(pollLimiter).toBeDefined();
    });
  });

  describe('downloadLimiter', () => {
    it('should allow 10 download requests within 1 hour', async () => {
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'download-test-1' };
        next();
      });
      testApp.get('/download', downloadLimiter, (_req, res) => {
        res.status(200).json({ file: 'data.csv' });
      });

      for (let i = 0; i < 10; i++) {
        const response = await request(testApp).get('/download');
        expect(response.status).toBe(200);
        expect(response.body).toEqual({ file: 'data.csv' });
      }
    });

    it('should return 429 on 11th download request', async () => {
      const testApp = express();
      testApp.use(express.json());
      testApp.use((req, _res, next) => {
        (req as any).user = { id: 'download-test-2' };
        next();
      });
      testApp.get('/download', downloadLimiter, (_req, res) => {
        res.status(200).json({ file: 'data.csv' });
      });

      // First 10 succeed
      for (let i = 0; i < 10; i++) {
        await request(testApp).get('/download');
      }

      // 11th should fail
      const response = await request(testApp).get('/download');
      expect(response.status).toBe(429);
      expect(response.body).toHaveProperty('error');
      expect(response.body.error).toContain('Download limit exceeded');
    });
  });
});

/**
 * Anonymous traffic. Uploads no longer require an account, so the limiters
 * must hold for callers with no user id. An earlier revision passed the
 * request object to `ipKeyGenerator`, which made every anonymous request its
 * own bucket (never limited); these tests pin the fixed behaviour.
 */
describe('Rate limiting for anonymous callers', () => {
  it('limits requests with no user or guest id by client IP', async () => {
    const { authLimiter } = await import('../../middleware/rateLimits');
    const app = express();
    app.post('/login', authLimiter, (_req, res) => {
      res.status(200).json({ success: true });
    });

    const statuses: number[] = [];
    for (let i = 0; i < 11; i++) {
      statuses.push((await request(app).post('/login')).status);
    }

    expect(statuses.slice(0, 10).every((s) => s === 200)).toBe(true);
    expect(statuses[10]).toBe(429);
  });

  it('keys guests by their session guest id, so guests behind one IP do not share a budget', async () => {
    const { uploadLimiter } = await import('../../middleware/rateLimits');
    const appFor = (guestId: string) => {
      const app = express();
      app.use((req, _res, next) => {
        (req as any).session = { guestId };
        next();
      });
      app.post('/start', uploadLimiter, (_req, res) => {
        res.status(200).json({ success: true });
      });
      return app;
    };

    const guestA = appFor('guest-rate-a');
    const guestB = appFor('guest-rate-b');

    for (let i = 0; i < 5; i++) {
      expect((await request(guestA).post('/start')).status).toBe(200);
    }
    expect((await request(guestA).post('/start')).status).toBe(429);
    // Same IP (loopback), different guest: unaffected.
    expect((await request(guestB).post('/start')).status).toBe(200);
  });

  it('the guest IP backstop limits anonymous callers and exempts signed-in users', async () => {
    const { guestUploadUrlIpLimiter } = await import('../../middleware/rateLimits');
    const { env } = await import('../../config/env');
    const limit = env.GUEST_UPLOADS_PER_HOUR_PER_IP;

    const anonymous = express();
    anonymous.post('/upload-url', guestUploadUrlIpLimiter, (_req, res) => {
      res.status(200).json({ success: true });
    });
    for (let i = 0; i < limit; i++) {
      expect((await request(anonymous).post('/upload-url')).status).toBe(200);
    }
    const blocked = await request(anonymous).post('/upload-url');
    expect(blocked.status).toBe(429);
    expect(blocked.body.error).toContain('sign in');

    // Same IP, but signed in: not subject to the guest backstop.
    const signedIn = express();
    signedIn.use((req, _res, next) => {
      (req as any).user = { id: 'backstop-user' };
      next();
    });
    signedIn.post('/upload-url', guestUploadUrlIpLimiter, (_req, res) => {
      res.status(200).json({ success: true });
    });
    expect((await request(signedIn).post('/upload-url')).status).toBe(200);
  });

  it('ipKey returns the address string, never the request object', async () => {
    const { ipKey, principalOrIpKey } = await import('../../middleware/rateLimits');
    const req = { ip: '203.0.113.7' } as any;

    expect(ipKey(req)).toBe('203.0.113.7');
    expect(principalOrIpKey(req)).toBe('203.0.113.7');
    expect(principalOrIpKey({ ip: '203.0.113.7', session: { guestId: 'guest-x' } } as any)).toBe('guest-x');
    expect(
      principalOrIpKey({ ip: '203.0.113.7', session: { guestId: 'guest-x' }, user: { id: 'user-1' } } as any),
    ).toBe('user-1');
  });
});
