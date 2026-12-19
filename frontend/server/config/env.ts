/**
 * Environment variable validation using envalid
 * Validates required environment variables at startup and provides type-safe access
 */

import { cleanEnv, str, port, bool, num, makeValidator, EnvError } from 'envalid';

/**
 * Validator for the session signing secret. Enforces a minimum length so that
 * misconfigured deployments fail fast at startup instead of running with a
 * weak secret. Express-session signs cookies with this value, so a short
 * secret materially weakens session integrity.
 */
const SESSION_SECRET_MIN_LENGTH = 32;
const sessionSecret = makeValidator<string>((input) => {
  if (typeof input !== 'string' || input.length < SESSION_SECRET_MIN_LENGTH) {
    throw new EnvError(
      `SESSION_SECRET must be at least ${SESSION_SECRET_MIN_LENGTH} characters`
    );
  }
  return input;
});

/**
 * Validated environment variables
 * Server will fail fast at startup if any required variables are missing
 */
export const env = cleanEnv(process.env, {
  // Required GCP configuration
  GOOGLE_CLOUD_PROJECT: str({
    desc: 'Google Cloud project ID',
  }),
  GCS_BUCKET_NAME: str({
    desc: 'Google Cloud Storage bucket name for file uploads',
  }),
  PUBSUB_TOPIC_ID: str({
    desc: 'Pub/Sub topic ID used to dispatch worker jobs',
  }),

  // Required security configuration
  SESSION_SECRET: sessionSecret({
    desc: 'Secret key for session signing (min 32 characters)',
  }),
  FRONTEND_URL: str({
    desc: 'Frontend origin URL for CORS whitelist',
  }),

  // Optional configuration with defaults
  PORT: port({
    default: 5001,
    desc: 'Port for Express server',
  }),
  NODE_ENV: str({
    default: 'development',
    choices: ['development', 'test', 'production'],
    desc: 'Node environment',
  }),

  // Open-access demo
  EMAIL_NOTIFICATIONS_ENABLED: bool({
    default: false,
    desc:
      'Offer "email me when it is ready" on running jobs. The API only records ' +
      'the request; the Python worker sends the mail, so enable this only when ' +
      'the worker has its mail settings and APP_BASE_URL configured (see notifications.py)',
  }),
  GUEST_UPLOADS_PER_HOUR_PER_IP: num({
    default: 60,
    desc: 'IP-keyed ceiling on anonymous uploads per hour (signed-in users exempt)',
  }),
  TRUST_PROXY_HOPS: num({
    default: 1,
    desc:
      'Reverse-proxy hops in front of the server in production (Cloud Run alone = 1; ' +
      'add one for each load balancer or proxy in front of it). Determines the ' +
      'client IP used by the rate limiters',
  }),
});
