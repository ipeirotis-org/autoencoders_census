/**
 * Rate limiting middleware
 * Prevents abuse of upload, polling, and download endpoints
 *
 * Uses express-rate-limit 8.0.2+ which fixes CVE-2026-30827
 * (IPv4-mapped IPv6 address bypass vulnerability)
 *
 * Keys, in order of preference:
 *   1. signed-in user id
 *   2. guest id from the session (anonymous visitor who started an upload)
 *   3. client IP
 *
 * Guests can discard their cookie to obtain a fresh guest id, so the routes
 * that create work also run an IP-keyed backstop (`guestUploadUrlIpLimiter`,
 * `guestStartJobIpLimiter`) BEFORE a guest identity is minted.
 *
 * Client IP comes from `req.ip`, which depends on Express's `trust proxy`
 * setting (see TRUST_PROXY_HOPS in config/env.ts). If the app sits behind
 * more proxies than configured, every visitor appears to share the proxy's
 * address and the IP-keyed limits become global limits.
 */

import rateLimit, { ipKeyGenerator } from 'express-rate-limit';
import type { Request } from 'express';
import { env } from '../config/env';

/**
 * Client IP key with IPv6 subnet folding.
 *
 * `ipKeyGenerator` takes the IP *string*. Passing the request object (as an
 * earlier revision did) returns the object itself, so every request got its
 * own bucket and unauthenticated traffic was never limited.
 */
export const ipKey = (req: Request): string => ipKeyGenerator(req.ip ?? 'unknown');

/**
 * Per-principal key: user id, else guest id, else IP.
 */
export const principalOrIpKey = (req: Request): string => {
  const userId = (req as any).user?.id;
  if (typeof userId === 'string' && userId.length > 0) return userId;
  const guestId = (req as any).session?.guestId;
  if (typeof guestId === 'string' && guestId.length > 0) return guestId;
  return ipKey(req);
};

const isSignedIn = (req: Request): boolean => Boolean((req as any).user?.id);

/**
 * Upload rate limiter
 * Limits: 5 requests per 15 minutes per principal
 *
 * Applied to endpoints that actually kick off a training job
 * (/api/jobs/start-job and the /api/upload fallback). Prevents Vertex AI
 * quota abuse. A separate, independent bucket (`uploadUrlLimiter`) is used
 * for the cheap /upload-url step so that a normal 3-step upload flow
 * consumes one slot from each bucket rather than halving the apparent
 * "uploads per 15 min" budget.
 */
export const uploadLimiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 5,
  keyGenerator: principalOrIpKey,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Upload limit exceeded. Try again in 15 minutes.' },
});

/**
 * Signed-URL request rate limiter
 * Limits: 5 requests per 15 minutes per principal
 *
 * Applied to /api/jobs/upload-url. Kept as an independent bucket from
 * `uploadLimiter` so a normal 3-step upload (one /upload-url call followed
 * by one /start-job call) does not consume two slots from the same budget.
 */
export const uploadUrlLimiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 5,
  keyGenerator: principalOrIpKey,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many upload URL requests. Try again in 15 minutes.' },
});

/**
 * IP backstop for anonymous uploads.
 * Limits: GUEST_UPLOADS_PER_HOUR_PER_IP (default 60) per hour per IP,
 * signed-in users exempt.
 *
 * The per-principal limiters above cannot stop a client that drops its
 * cookie on every request, because each request would mint a new guest id.
 * This limiter is keyed by IP only and must run before `ensurePrincipal`,
 * so a flood is rejected before any session document is written. The
 * default is deliberately loose: a classroom behind one NAT address shares
 * a single bucket.
 *
 * Two instances so one upload (upload-url + start-job) costs one slot in
 * each bucket instead of two slots in one.
 */
function makeGuestIpLimiter() {
  return rateLimit({
    windowMs: 60 * 60 * 1000, // 1 hour
    max: env.GUEST_UPLOADS_PER_HOUR_PER_IP,
    keyGenerator: ipKey,
    skip: isSignedIn,
    standardHeaders: true,
    legacyHeaders: false,
    message: {
      error:
        'Too many uploads from this network. Try again in an hour, or sign in to continue.',
    },
  });
}

export const guestUploadUrlIpLimiter = makeGuestIpLimiter();
export const guestStartJobIpLimiter = makeGuestIpLimiter();

/**
 * Authentication rate limiter
 * Limits: 10 requests per 15 minutes per IP
 *
 * Applied to login, signup, and password reset request/reset endpoints.
 * Throttles online brute-force and credential-stuffing attacks while still
 * accommodating legitimate users who mistype a password a few times. Keyed
 * by IP only (not user ID) since unauthenticated requests have no user.
 */
export const authLimiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 10,
  keyGenerator: ipKey,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many authentication attempts. Try again in 15 minutes.' },
});

/**
 * Poll rate limiter
 * Limits: 60 requests per minute per principal
 * Prevents excessive status checking
 */
export const pollLimiter = rateLimit({
  windowMs: 60 * 1000, // 1 minute
  max: 60,
  keyGenerator: principalOrIpKey,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many status checks. Slow down polling.' },
});

/**
 * Download rate limiter
 * Limits: 10 requests per hour per principal
 * Prevents excessive result downloads
 */
export const downloadLimiter = rateLimit({
  windowMs: 60 * 60 * 1000, // 1 hour
  max: 10,
  keyGenerator: principalOrIpKey,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Download limit exceeded. Try again in an hour.' },
});

/**
 * Email-notification request limiter
 * Limits: 5 requests per hour per principal
 *
 * Applied to POST /api/jobs/:id/notify. Each accepted request can cause one
 * outbound email, so this bounds how much mail a single visitor can make
 * the service send.
 */
export const notifyLimiter = rateLimit({
  windowMs: 60 * 60 * 1000, // 1 hour
  max: 5,
  keyGenerator: principalOrIpKey,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many notification requests. Try again in an hour.' },
});
