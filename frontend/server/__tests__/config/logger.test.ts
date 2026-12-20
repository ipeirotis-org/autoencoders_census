/**
 * Tests for Winston logger configuration
 */

import { describe, it, expect, jest } from '@jest/globals';
import { Writable } from 'stream';
import winston from 'winston';

describe('Logger configuration', () => {
  it('should export logger instance', async () => {
    const loggerModule = await import('../../config/logger');
    expect(loggerModule.logger).toBeDefined();
  });

  it('should have info method', async () => {
    const loggerModule = await import('../../config/logger');
    expect(typeof loggerModule.logger.info).toBe('function');
  });

  it('should have error method', async () => {
    const loggerModule = await import('../../config/logger');
    expect(typeof loggerModule.logger.error).toBe('function');
  });

  it('should have warn method', async () => {
    const loggerModule = await import('../../config/logger');
    expect(typeof loggerModule.logger.warn).toBe('function');
  });

  it('should log structured JSON data', async () => {
    const loggerModule = await import('../../config/logger');
    const spy = jest.spyOn(loggerModule.logger, 'info');

    loggerModule.logger.info('Test message', { userId: '123', action: 'test' });

    expect(spy).toHaveBeenCalledWith('Test message', { userId: '123', action: 'test' });
    spy.mockRestore();
  });

  it('should log errors with stack traces', async () => {
    const loggerModule = await import('../../config/logger');
    const spy = jest.spyOn(loggerModule.logger, 'error');
    const testError = new Error('Test error');

    loggerModule.logger.error('Error occurred', { error: testError.message, stack: testError.stack });

    expect(spy).toHaveBeenCalled();
    spy.mockRestore();
  });

  it('should use Console transport in test environment', async () => {
    const loggerModule = await import('../../config/logger');
    // In test env, logger should have at least one transport
    expect(loggerModule.logger.transports.length).toBeGreaterThan(0);
  });
});

/** Collects what a logger writes, one string per write. */
function capture(): { stream: Writable; lines: string[] } {
  const lines: string[] = [];
  const stream = new Writable({
    write(chunk, _encoding, done) {
      lines.push(chunk.toString());
      done();
    },
  });
  return { stream, lines };
}

describe('Production logger', () => {
  it('writes one JSON line per entry, with the severity Cloud Logging reads', async () => {
    const { createAppLogger } = await import('../../config/logger');
    const { stream, lines } = capture();
    const log = createAppLogger('production', stream);

    log.info('Job started', { jobId: 'abc', userId: 'guest-1' });
    log.warn('Slow request');
    log.error('Upload failed', { error: 'boom' });

    expect(lines).toHaveLength(3);
    for (const line of lines) expect(line.endsWith('\n')).toBe(true);
    const [info, warn, error] = lines.map((line) => JSON.parse(line));
    expect(info).toMatchObject({
      severity: 'INFO', message: 'Job started', jobId: 'abc', userId: 'guest-1',
    });
    expect(typeof info.timestamp).toBe('string');
    expect(warn).toMatchObject({ severity: 'WARNING', message: 'Slow request' });
    expect(error).toMatchObject({ severity: 'ERROR', message: 'Upload failed', error: 'boom' });
  });

  it('leaves debug entries out', async () => {
    const { createAppLogger } = await import('../../config/logger');
    const { stream, lines } = capture();

    createAppLogger('production', stream).debug('noise');

    expect(lines).toHaveLength(0);
  });

  it('sends nothing to a logging API: its only transport is the output stream', async () => {
    const { buildTransports } = await import('../../config/logger');
    const { stream } = capture();

    const transports = buildTransports('production', stream);

    expect(transports).toHaveLength(1);
    expect(transports[0]).toBeInstanceOf(winston.transports.Stream);
  });
});

describe('A failing log transport', () => {
  // The Cloud Logging transport once refused every entry (no permission) and
  // the unhandled 'error' event ended the process. Whatever the transport, a
  // failure must be reported and survived.
  it('is reported on stderr instead of ending the process', async () => {
    const { createAppLogger } = await import('../../config/logger');
    const log = createAppLogger('production', capture().stream);
    const stderr = jest.spyOn(process.stderr, 'write').mockImplementation(() => true);

    try {
      expect(() => log.emit('error', new Error('7 PERMISSION_DENIED'))).not.toThrow();
      expect(stderr).toHaveBeenCalledWith('Logger transport error: 7 PERMISSION_DENIED\n');
    } finally {
      stderr.mockRestore();
    }
  });

  it('is survived by the shared logger too', async () => {
    const { logger } = await import('../../config/logger');
    const stderr = jest.spyOn(process.stderr, 'write').mockImplementation(() => true);

    try {
      expect(logger.listenerCount('error')).toBeGreaterThan(0);
      expect(() => logger.emit('error', new Error('transport down'))).not.toThrow();
    } finally {
      stderr.mockRestore();
    }
  });

  it('is survived when a real transport fails while writing an entry', async () => {
    const { createAppLogger } = await import('../../config/logger');
    const { stream, lines } = capture();
    const log = createAppLogger('production', stream);
    // Behaves like a network transport whose request is refused.
    class RefusingTransport extends winston.Transport {
      log(_info: unknown, done: () => void) {
        setImmediate(() => this.emit('error', new Error('7 PERMISSION_DENIED')));
        done();
      }
    }
    log.add(new RefusingTransport());
    const stderr = jest.spyOn(process.stderr, 'write').mockImplementation(() => true);

    try {
      log.info('first');
      await new Promise((resolve) => setImmediate(resolve));
      await new Promise((resolve) => setImmediate(resolve));
      log.info('second');
      await new Promise((resolve) => setImmediate(resolve));

      expect(stderr).toHaveBeenCalledWith('Logger transport error: 7 PERMISSION_DENIED\n');
    } finally {
      stderr.mockRestore();
    }
    expect(lines.map((line) => JSON.parse(line).message)).toEqual(['first', 'second']);
  });

  it('does not stop later entries from being written', async () => {
    const { createAppLogger } = await import('../../config/logger');
    const { stream, lines } = capture();
    const log = createAppLogger('production', stream);
    const stderr = jest.spyOn(process.stderr, 'write').mockImplementation(() => true);

    try {
      log.emit('error', new Error('transport down'));
      log.info('still here');
    } finally {
      stderr.mockRestore();
    }

    expect(lines).toHaveLength(1);
    expect(JSON.parse(lines[0]).message).toBe('still here');
  });
});
