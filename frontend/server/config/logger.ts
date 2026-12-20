/**
 * Winston logger
 *
 * - Production: one JSON object per line on stdout. Cloud Run collects the
 *   container's output and turns each JSON line into a structured log entry,
 *   taking its level from `severity`. Nothing is sent over the network and no
 *   IAM permission is involved, so writing a log entry cannot fail.
 * - Development and test: readable console output.
 *
 * Production used to send entries to the Cloud Logging API instead. When the
 * service's runtime account lacked permission to write logs, the first entry
 * was refused, the logger emitted an unhandled 'error' event, and the whole
 * process exited: every logged event restarted the server.
 */

import winston from 'winston';
import { env } from './env';

/** Cloud Logging severity for each winston level. */
const SEVERITY: Record<string, string> = {
  error: 'ERROR',
  warn: 'WARNING',
  info: 'INFO',
  http: 'INFO',
  verbose: 'DEBUG',
  debug: 'DEBUG',
  silly: 'DEBUG',
};

/** Adds the `severity` field Cloud Logging reads from a JSON line. */
export const cloudSeverity = winston.format((info) => {
  info.severity = SEVERITY[info.level] ?? 'DEFAULT';
  return info;
});

/**
 * Transports for an environment. `out` is where production entries go; it is
 * a parameter so tests can read what was written.
 */
export function buildTransports(
  nodeEnv: string,
  out: NodeJS.WritableStream = process.stdout,
): winston.transport[] {
  if (nodeEnv === 'production') {
    return [
      new winston.transports.Stream({
        stream: out,
        format: winston.format.combine(cloudSeverity(), winston.format.json()),
      }),
    ];
  }
  return [
    new winston.transports.Console({
      format: winston.format.combine(
        winston.format.colorize(),
        winston.format.simple()
      ),
    }),
  ];
}

/** Logger for an environment; see `buildTransports` for `out`. */
export function createAppLogger(
  nodeEnv: string,
  out: NodeJS.WritableStream = process.stdout,
): winston.Logger {
  const created = winston.createLogger({
    level: nodeEnv === 'production' ? 'info' : 'debug',
    format: winston.format.combine(
      winston.format.timestamp(),
      winston.format.errors({ stack: true }),
      winston.format.json()
    ),
    transports: buildTransports(nodeEnv, out),
    // Don't exit on handled exceptions
    exitOnError: false,
  });

  // A transport that fails emits 'error' on the logger. With no listener Node
  // treats that as an uncaught exception and the process exits. Losing a log
  // entry must never stop the server: say so on stderr and carry on.
  created.on('error', (err: unknown) => {
    const reason = err instanceof Error ? err.message : String(err);
    process.stderr.write(`Logger transport error: ${reason}\n`);
  });

  return created;
}

/**
 * Winston logger instance
 * - Supports structured logging with metadata
 */
export const logger = createAppLogger(env.NODE_ENV);
