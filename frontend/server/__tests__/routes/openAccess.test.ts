/**
 * Open-access (no login) behaviour of the jobs API.
 *
 * Covers the contract the SPA relies on now that uploads do not need an
 * account:
 *   - anonymous visitors get a guest identity on upload and own their jobs
 *   - job status / export are readable by the owner or with the share key,
 *     and by nobody else
 *   - responses never leak internal fields (owner id, storage path, share
 *     key to non-owners, notification address)
 *   - the job list, the size check on start-job, and the notify endpoint
 */

import { describe, it, expect, jest, beforeEach } from '@jest/globals';
import express from 'express';
import request from 'supertest';
import { Readable } from 'stream';

type AnyFn = (...args: any[]) => any;

// ---- In-memory Firestore stand-in -----------------------------------------

const jobs = new Map<string, Record<string, any>>();

function docSnapshot(id: string) {
  const data = jobs.get(id);
  return {
    id,
    exists: data !== undefined,
    data: () => (data ? { ...data } : undefined),
    ref: { id },
  };
}

function docRef(id: string) {
  return {
    id,
    get: jest.fn<AnyFn>(async () => docSnapshot(id)),
    create: jest.fn<AnyFn>(async (data: Record<string, any>) => {
      if (jobs.has(id)) {
        const err: any = new Error('ALREADY_EXISTS');
        err.code = 6;
        throw err;
      }
      jobs.set(id, { ...data });
    }),
    update: jest.fn<AnyFn>(async (patch: Record<string, any>) => {
      jobs.set(id, { ...(jobs.get(id) || {}), ...patch });
    }),
  };
}

/**
 * Query stand-in with the Firestore behaviour the list route depends on:
 * results come back ordered by document id (not by creation time), `limit`
 * truncates that order, and `startAfter` resumes past a cursor document.
 */
function query(field: string, value: unknown, limit?: number, after?: string) {
  const q: any = {
    select: () => q,
    orderBy: () => q,
    limit: (n: number) => query(field, value, n, after),
    startAfter: (snapshot: { id: string }) => query(field, value, limit, snapshot.id),
    get: async () => {
      let ids = [...jobs.entries()]
        .filter(([, data]) => data[field] === value)
        .map(([id]) => id)
        .sort();
      if (after !== undefined) ids = ids.filter((id) => id > after);
      if (limit !== undefined) ids = ids.slice(0, limit);
      const docs = ids.map((id) => docSnapshot(id));
      return { docs, empty: docs.length === 0, size: docs.length };
    },
  };
  return q;
}

const mockPublishMessage = jest.fn<AnyFn>();
const mockGetMetadata = jest.fn<AnyFn>();
const mockFileDelete = jest.fn<AnyFn>();
const mockGetSignedUrl = jest.fn<AnyFn>();
const mockCreateReadStream = jest.fn<AnyFn>();
const mockFile = jest.fn<AnyFn>();

jest.unstable_mockModule('../../config/gcp-clients', () => ({
  storage: {
    bucket: jest.fn(() => ({
      file: (name: string) => {
        mockFile(name);
        return {
          getSignedUrl: mockGetSignedUrl,
          getMetadata: mockGetMetadata,
          delete: mockFileDelete,
          createReadStream: () => mockCreateReadStream(name),
        };
      },
    })),
  },
  firestore: {
    collection: jest.fn(() => ({
      doc: (id: string) => docRef(id),
      where: (field: string, _op: string, value: unknown) => query(field, value),
    })),
    batch: () => {
      const writes: Array<{ id: string; patch: Record<string, any> }> = [];
      return {
        update: (ref: { id: string }, patch: Record<string, any>) => writes.push({ id: ref.id, patch }),
        commit: async () => {
          for (const { id, patch } of writes) jobs.set(id, { ...(jobs.get(id) || {}), ...patch });
        },
      };
    },
    runTransaction: async (fn: AnyFn) =>
      fn({
        get: async (ref: { id: string }) => docSnapshot(ref.id),
        update: (ref: { id: string }, patch: Record<string, any>) => {
          jobs.set(ref.id, { ...(jobs.get(ref.id) || {}), ...patch });
        },
      }),
  },
  pubsub: {
    topic: jest.fn(() => ({ publishMessage: mockPublishMessage })),
  },
}));

const passThrough = (_req: any, _res: any, next: any) => next();

jest.unstable_mockModule('../../middleware/rateLimits', () => ({
  uploadLimiter: passThrough,
  uploadUrlLimiter: passThrough,
  pollLimiter: passThrough,
  downloadLimiter: passThrough,
  notifyLimiter: passThrough,
  guestUploadUrlIpLimiter: passThrough,
  guestStartJobIpLimiter: passThrough,
}));

jest.unstable_mockModule('../../services/vertexAi', () => ({
  cancelVertexAIJob: jest.fn<AnyFn>().mockResolvedValue(true),
}));

jest.unstable_mockModule('../../config/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn() },
}));

const mockEnv = {
  GCS_BUCKET_NAME: 'test-bucket',
  PUBSUB_TOPIC_ID: 'test-topic',
  EMAIL_NOTIFICATIONS_ENABLED: false,
};
jest.unstable_mockModule('../../config/env', () => ({ env: mockEnv }));

// ---- Test app --------------------------------------------------------------

/**
 * Build an app whose caller is described by `who`:
 *   - `user`    -> signed-in account (stand-in for Passport)
 *   - `session` -> the express-session object for this browser; pass the
 *                  same object across apps to act as "the same browser"
 */
async function buildApp(who: { user?: { id: string; email?: string }; session?: Record<string, any> | null } = {}) {
  const { jobsRouter } = await import('../../routes/jobs');
  const app = express();
  app.use(express.json());
  app.use((req: any, _res: any, next: any) => {
    if (who.user) req.user = who.user;
    if (who.session !== null) req.session = who.session ?? { cookie: {} };
    next();
  });
  app.use('/api/jobs', jobsRouter);
  return app;
}

const JOB_ID = '123e4567-e89b-42d3-a456-426614174000';
const OTHER_JOB_ID = '223e4567-e89b-42d3-a456-426614174000';
const DAY_MS = 24 * 60 * 60 * 1000;

function seedJob(id: string, overrides: Record<string, any> = {}) {
  jobs.set(id, {
    status: 'complete',
    createdAt: new Date(),
    userId: 'user-123',
    ownerKind: 'user',
    gcsFileName: 'uploads/user-123/file.csv',
    modelType: 'chow_liu',
    shareToken: 'share-key-0123456789abcdef',
    fileName: 'survey.csv',
    fileSize: 2048,
    stats: { total_rows: 100 },
    outliers: [{ data: { q1: 'a' }, reconstruction_error: 1.5, contributions: [] }],
    claimedAt: new Date(),
    vertexJobName: 'projects/x/locations/y/trainingPipelines/z',
    ...overrides,
  });
}

beforeEach(() => {
  jest.clearAllMocks();
  mockCreateReadStream.mockReset();
  jobs.clear();
  mockEnv.EMAIL_NOTIFICATIONS_ENABLED = false;
  mockPublishMessage.mockResolvedValue('msg-1');
  mockGetMetadata.mockResolvedValue([{ size: '2048' }]);
  mockFileDelete.mockResolvedValue(undefined);
  mockGetSignedUrl.mockResolvedValue(['https://storage.example/signed']);
});

// ---- Upload as a guest -----------------------------------------------------

describe('anonymous upload', () => {
  it('upload-url mints a guest identity and scopes the storage path to it', async () => {
    const session: Record<string, any> = { cookie: {} };
    const app = await buildApp({ session });

    const res = await request(app)
      .post('/api/jobs/upload-url')
      .send({ filename: 'survey.csv', contentType: 'text/csv' });

    expect(res.status).toBe(200);
    expect(session.guestId).toMatch(/^guest-[0-9a-f-]{36}$/);
    expect(res.body.gcsFileName.startsWith(`uploads/${session.guestId}/`)).toBe(true);
    // Guest sessions last as long as the results do (7 days), not 24 hours.
    expect(session.cookie.maxAge).toBe(7 * DAY_MS);
  });

  it('reuses the guest identity on later uploads from the same browser', async () => {
    const session: Record<string, any> = { cookie: {} };
    const app = await buildApp({ session });

    await request(app).post('/api/jobs/upload-url').send({ filename: 'a.csv' });
    const first = session.guestId;
    await request(app).post('/api/jobs/upload-url').send({ filename: 'b.csv' });

    expect(session.guestId).toBe(first);
  });

  it('a signed-in user keeps their own namespace and gets no guest id', async () => {
    const session: Record<string, any> = { cookie: {} };
    const app = await buildApp({ user: { id: 'user-123' }, session });

    const res = await request(app).post('/api/jobs/upload-url').send({ filename: 'a.csv' });

    expect(res.status).toBe(200);
    expect(res.body.gcsFileName.startsWith('uploads/user-123/')).toBe(true);
    expect(session.guestId).toBeUndefined();
  });

  it('start-job records a guest-owned job with a share key and an expiry', async () => {
    const session: Record<string, any> = { cookie: {}, guestId: 'guest-abc' };
    const app = await buildApp({ session });

    const res = await request(app).post('/api/jobs/start-job').send({
      jobId: JOB_ID,
      gcsFileName: 'uploads/guest-abc/file.csv',
      modelType: 'chow_liu',
      fileName: 'C:\\Users\\me\\My Survey.csv',
    });

    expect(res.status).toBe(200);
    const doc = jobs.get(JOB_ID)!;
    expect(doc.userId).toBe('guest-abc');
    expect(doc.ownerKind).toBe('guest');
    expect(doc.status).toBe('queued');
    expect(doc.shareToken).toMatch(/^[A-Za-z0-9_-]{32}$/);
    expect(doc.fileName).toBe('My Survey.csv'); // path stripped, display only
    expect(doc.fileSize).toBe(2048); // from storage metadata, not the client
    expect(doc.expireAt.getTime() - doc.createdAt.getTime()).toBe(7 * DAY_MS);
    expect(mockPublishMessage).toHaveBeenCalledTimes(1);
  });

  it('start-job for a signed-in user sets no expiry', async () => {
    const app = await buildApp({ user: { id: 'user-123' } });

    const res = await request(app).post('/api/jobs/start-job').send({
      jobId: JOB_ID,
      gcsFileName: 'uploads/user-123/file.csv',
    });

    expect(res.status).toBe(200);
    const doc = jobs.get(JOB_ID)!;
    expect(doc.ownerKind).toBe('user');
    expect(doc.expireAt).toBeUndefined();
    expect(doc).not.toHaveProperty('responseTimeColumn');
    expect(JSON.parse(mockPublishMessage.mock.calls[0][0].data.toString())).not.toHaveProperty('responseTimeColumn');
  });

  it.each(['chow_liu', 'autoencoder'])('passes the exact timing header to %s', async (modelType) => {
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });
    const responseTimeColumn = '  Διάρκεια (seconds), Q1 / Q2  ';
    const body = {
      jobId: JOB_ID,
      gcsFileName: 'uploads/guest-abc/file.csv',
      modelType,
      responseTimeColumn,
    };
    await request(app).post('/api/jobs/start-job').send(body).expect(200);
    expect(jobs.get(JOB_ID)!.responseTimeColumn).toBe(responseTimeColumn);
    expect(JSON.parse(mockPublishMessage.mock.calls[0][0].data.toString()).responseTimeColumn)
      .toBe(responseTimeColumn);

    await request(app).post('/api/jobs/start-job').send(body).expect(200);
    await request(app).post('/api/jobs/start-job').send({ ...body, responseTimeColumn: 'other' }).expect(409);
    expect(mockPublishMessage).toHaveBeenCalledTimes(2);
  });

  it('rejects invalid timing headers before creating or publishing the job', async () => {
    const app = await buildApp({ user: { id: 'user-123' } });
    const body = { jobId: JOB_ID, gcsFileName: 'uploads/user-123/file.csv' };
    for (const responseTimeColumn of [
      null, 1, {}, ['time'], '', '   ', 'a\nb', '\u0000', 'a\u202eb', 'a\u2028b', 'a'.repeat(257),
    ]) {
      const res = await request(app).post('/api/jobs/start-job').send({ ...body, responseTimeColumn });
      expect(res.status).toBe(400);
      expect(res.body.details[0].field).toBe('responseTimeColumn');
    }
    expect(jobs.size).toBe(0);
    expect(mockPublishMessage).not.toHaveBeenCalled();
    // Supplementary-plane characters each count once, as in Python.
    await request(app).post('/api/jobs/start-job')
      .send({ ...body, responseTimeColumn: '⏱' + '😀'.repeat(255) }).expect(200);
  });

  it('start-job without any identity is rejected and creates nothing', async () => {
    const session: Record<string, any> = { cookie: {} };
    const app = await buildApp({ session });

    const res = await request(app).post('/api/jobs/start-job').send({
      jobId: JOB_ID,
      gcsFileName: 'uploads/guest-abc/file.csv',
    });

    expect(res.status).toBe(401);
    expect(session.guestId).toBeUndefined(); // no identity minted here
    expect(jobs.size).toBe(0);
    expect(mockPublishMessage).not.toHaveBeenCalled();
  });

  it("start-job refuses another principal's upload path", async () => {
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });

    const res = await request(app).post('/api/jobs/start-job').send({
      jobId: JOB_ID,
      gcsFileName: 'uploads/guest-someone-else/file.csv',
    });

    expect(res.status).toBe(403);
    expect(jobs.size).toBe(0);
  });

  it('start-job rejects and deletes an upload over 100 MB', async () => {
    mockGetMetadata.mockResolvedValue([{ size: String(100 * 1024 * 1024 + 1) }]);
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });

    const res = await request(app).post('/api/jobs/start-job').send({
      jobId: JOB_ID,
      gcsFileName: 'uploads/guest-abc/big.csv',
    });

    expect(res.status).toBe(413);
    expect(mockFileDelete).toHaveBeenCalledTimes(1);
    expect(jobs.size).toBe(0);
    expect(mockPublishMessage).not.toHaveBeenCalled();
  });

  it('start-job reports a missing upload instead of queueing it', async () => {
    mockGetMetadata.mockRejectedValue(Object.assign(new Error('No such object'), { code: 404 }));
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });

    const res = await request(app).post('/api/jobs/start-job').send({
      jobId: JOB_ID,
      gcsFileName: 'uploads/guest-abc/missing.csv',
    });

    expect(res.status).toBe(400);
    expect(jobs.size).toBe(0);
  });

  it('start-job still proceeds when storage metadata is temporarily unreadable', async () => {
    mockGetMetadata.mockRejectedValue(Object.assign(new Error('backend error'), { code: 503 }));
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });

    const res = await request(app).post('/api/jobs/start-job').send({
      jobId: JOB_ID,
      gcsFileName: 'uploads/guest-abc/file.csv',
    });

    expect(res.status).toBe(200);
    expect(jobs.get(JOB_ID)!.fileSize).toBeUndefined();
  });
});

// ---- Reading results -------------------------------------------------------

describe('job-status access', () => {
  it('lets the guest who owns the job read it from the same browser', async () => {
    seedJob(JOB_ID, { userId: 'guest-abc', ownerKind: 'guest' });
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });

    const res = await request(app).get(`/api/jobs/job-status/${JOB_ID}`);

    expect(res.status).toBe(200);
    expect(res.body.access).toBe('owner');
    expect(res.body.ownerKind).toBe('guest');
    expect(res.body.outliers).toHaveLength(1);
    expect(res.body).not.toHaveProperty('surveySignals');
    expect(typeof res.body.expiresAt).toBe('string');
  });

  it('serves completed survey diagnostics to authorized viewers only', async () => {
    const surveySignals = { timing: { column: 'Duration', valid_rows: 85, median_seconds: 65 } };
    const outliers = [{
      data: { q1: 'a' }, reconstruction_error: 1.5, straightlined: false,
      auto_rpr: 0.25, response_seconds: 12, time_percentile: 0.1,
    }];
    seedJob(JOB_ID, { surveySignals, outliers, responseTimeColumn: 'Duration' });
    const owner = await buildApp({ user: { id: 'user-123' } });
    const viewer = await buildApp({ session: null });
    const url = `/api/jobs/job-status/${JOB_ID}`;
    await request(viewer).get(url).expect(404);
    for (const res of [
      await request(owner).get(url),
      await request(viewer).get(url).query({ key: 'share-key-0123456789abcdef' }),
    ]) {
      expect(res.status).toBe(200);
      expect(res.body.surveySignals).toEqual(surveySignals);
      expect(res.body.outliers).toEqual(outliers);
      expect(res.body).not.toHaveProperty('responseTimeColumn');
    }
    const list = await request(owner).get('/api/jobs');
    expect(list.body.jobs[0]).not.toHaveProperty('surveySignals');
    expect(list.body.jobs[0]).not.toHaveProperty('responseTimeColumn');
    seedJob(JOB_ID, { status: 'processing', responseTimeColumn: 'Duration', surveySignals });
    expect((await request(owner).get(url)).body).not.toHaveProperty('surveySignals');
  });

  it('hides the job from a different guest and from visitors with no session', async () => {
    seedJob(JOB_ID, { userId: 'guest-abc', ownerKind: 'guest' });

    const otherGuest = await buildApp({ session: { cookie: {}, guestId: 'guest-other' } });
    const noSession = await buildApp({ session: { cookie: {} } });
    const otherUser = await buildApp({ user: { id: 'user-999' } });

    for (const app of [otherGuest, noSession, otherUser]) {
      const res = await request(app).get(`/api/jobs/job-status/${JOB_ID}`);
      expect(res.status).toBe(404);
      expect(res.body).toEqual({ status: 'not_found' });
    }
  });

  it('lets anyone holding the share key read the job, on any device', async () => {
    seedJob(JOB_ID);
    const app = await buildApp({ session: null }); // no cookie at all

    const res = await request(app)
      .get(`/api/jobs/job-status/${JOB_ID}`)
      .query({ key: 'share-key-0123456789abcdef' });

    expect(res.status).toBe(200);
    expect(res.body.access).toBe('link');
    expect(res.body.status).toBe('complete');
  });

  it('rejects a wrong, malformed, or missing share key', async () => {
    seedJob(JOB_ID);
    const app = await buildApp({ session: null });

    for (const key of ['share-key-0123456789abcdeX', 'short', '../../etc/passwd', '']) {
      const res = await request(app).get(`/api/jobs/job-status/${JOB_ID}`).query({ key });
      expect(res.status).toBe(404);
    }
  });

  it('does not accept a share key for a job that has none', async () => {
    seedJob(JOB_ID, { shareToken: undefined });
    const app = await buildApp({ session: null });

    const res = await request(app)
      .get(`/api/jobs/job-status/${JOB_ID}`)
      .query({ key: 'undefined-undefined-undefined' });

    expect(res.status).toBe(404);
  });

  it('expires share links and guest ownership after 7 days', async () => {
    const eightDaysAgo = new Date(Date.now() - 8 * DAY_MS);
    seedJob(JOB_ID, { createdAt: eightDaysAgo });
    seedJob(OTHER_JOB_ID, { createdAt: eightDaysAgo, userId: 'guest-abc', ownerKind: 'guest' });

    const viaLink = await request(await buildApp({ session: null }))
      .get(`/api/jobs/job-status/${JOB_ID}`)
      .query({ key: 'share-key-0123456789abcdef' });
    expect(viaLink.status).toBe(404);

    const guestOwner = await request(
      await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } }),
    ).get(`/api/jobs/job-status/${OTHER_JOB_ID}`);
    expect(guestOwner.status).toBe(404);
  });

  it('keeps old jobs readable by the account that owns them', async () => {
    seedJob(JOB_ID, { createdAt: new Date(Date.now() - 60 * DAY_MS) });
    const app = await buildApp({ user: { id: 'user-123' } });

    const res = await request(app).get(`/api/jobs/job-status/${JOB_ID}`);

    expect(res.status).toBe(200);
    expect(res.body.access).toBe('owner');
    expect(res.body.expiresAt).toBeNull();
  });

  it('never returns internal fields, and gives the share key to the owner only', async () => {
    seedJob(JOB_ID, { notifyEmail: 'someone@example.com', notifyState: 'pending' });

    const owner = await request(await buildApp({ user: { id: 'user-123' } })).get(
      `/api/jobs/job-status/${JOB_ID}`,
    );
    const viewer = await request(await buildApp({ session: null }))
      .get(`/api/jobs/job-status/${JOB_ID}`)
      .query({ key: 'share-key-0123456789abcdef' });

    for (const res of [owner, viewer]) {
      expect(res.status).toBe(200);
      for (const field of ['userId', 'gcsFileName', 'shareToken', 'notifyEmail', 'claimedAt', 'vertexJobName']) {
        expect(res.body).not.toHaveProperty(field);
      }
      expect(JSON.stringify(res.body)).not.toContain('someone@example.com');
    }

    expect(owner.body.shareKey).toBe('share-key-0123456789abcdef');
    expect(owner.body.notifyState).toBe('pending');
    expect(viewer.body).not.toHaveProperty('shareKey');
    expect(viewer.body).not.toHaveProperty('notifyState');
  });
});

describe('export access', () => {
  it('serves the CSV to a share-key holder and 404s without the key', async () => {
    seedJob(JOB_ID);
    const app = await buildApp({ session: null });

    const withKey = await request(app)
      .get(`/api/jobs/${JOB_ID}/export`)
      .query({ key: 'share-key-0123456789abcdef' });
    expect(withKey.status).toBe(200);
    expect(withKey.headers['content-disposition']).toContain(`outliers-${JOB_ID}.csv`);
    expect(withKey.text).toBe('q1,reconstruction_error\na,1.5');

    const withoutKey = await request(app).get(`/api/jobs/${JOB_ID}/export`);
    expect(withoutKey.status).toBe(404);
  });

  it('preserves scores and the original cells in the fallback CSV, including name collisions', async () => {
    seedJob(JOB_ID, { outliers: [
      {
        data: { '=question': '+answer', auto_rpr: null }, reconstruction_error: 1,
        straightlined: false, auto_rpr: 0,
      },
      {
        data: { '=question': 'x', auto_rpr: 'original' }, reconstruction_error: 0.4,
        straightlined: true, auto_rpr: 0.89, response_seconds: 15, time_percentile: 0,
      },
    ] });
    const res = await request(await buildApp({ user: { id: 'user-123' } }))
      .get(`/api/jobs/${JOB_ID}/export`).expect(200);
    expect(res.text.split('\n')).toEqual([
      "'=question,auto_rpr,reconstruction_error,straightlined,auto_rpr (2),response_seconds,time_percentile",
      "'+answer,,1,false,0,,",
      "x,original,0.4,true,0.89,15,0",
    ]);
  });

  it("streams the worker's full per-row export when the job has one", async () => {
    seedJob(JOB_ID, { resultsCsvPath: `results/${JOB_ID}.csv` });
    const csv = [
      'row,q1,q1 (predicted),reconstruction_error,straightlined,auto_rpr,response_seconds,time_percentile\n',
      '7,a,b,0.91,false,0.24,10,0.3\n',
    ];
    mockCreateReadStream.mockImplementation(() => Readable.from(csv));

    const res = await request(await buildApp({ session: null }))
      .get(`/api/jobs/${JOB_ID}/export`)
      .query({ key: 'share-key-0123456789abcdef' });

    expect(res.status).toBe(200);
    expect(res.headers['content-type']).toContain('text/csv');
    expect(res.headers['content-disposition']).toContain(`results-${JOB_ID}.csv`);
    expect(res.text).toBe(csv.join(''));
    expect(mockCreateReadStream).toHaveBeenCalledWith(`results/${JOB_ID}.csv`);
  });

  it('gives the full export the same access rule as the short one', async () => {
    seedJob(JOB_ID, { resultsCsvPath: `results/${JOB_ID}.csv` });
    const res = await request(await buildApp({ session: null })).get(`/api/jobs/${JOB_ID}/export`);
    expect(res.status).toBe(404);
    expect(mockCreateReadStream).not.toHaveBeenCalled();
  });

  it('never streams an object other than the job\'s own export', async () => {
    // A document pointing somewhere else (another job's export, an upload)
    // falls back to the rows stored on the job itself.
    seedJob(JOB_ID, { resultsCsvPath: 'uploads/user-999/secret.csv' });

    const res = await request(await buildApp({ user: { id: 'user-123' } })).get(
      `/api/jobs/${JOB_ID}/export`,
    );

    expect(res.status).toBe(200);
    expect(res.headers['content-disposition']).toContain(`outliers-${JOB_ID}.csv`);
    expect(mockCreateReadStream).not.toHaveBeenCalled();
    expect(mockFile).not.toHaveBeenCalledWith('uploads/user-999/secret.csv');
  });

  it('answers 500 when the stored export cannot be read', async () => {
    seedJob(JOB_ID, { resultsCsvPath: `results/${JOB_ID}.csv` });
    mockCreateReadStream.mockImplementation(
      () =>
        new Readable({
          read() {
            this.destroy(new Error('object not found'));
          },
        }),
    );

    const res = await request(await buildApp({ user: { id: 'user-123' } })).get(
      `/api/jobs/${JOB_ID}/export`,
    );
    expect(res.status).toBe(500);
  });
});

describe('score histogram', () => {
  const histogram = { binEdges: [0, 0.5, 1], counts: [9, 1], totalRows: 10, outlierThreshold: 0.8 };

  it('is returned to the owner and to a share-key holder', async () => {
    seedJob(JOB_ID, { errorHistogram: histogram, resultsCsvPath: `results/${JOB_ID}.csv` });

    const owner = await request(await buildApp({ user: { id: 'user-123' } })).get(
      `/api/jobs/job-status/${JOB_ID}`,
    );
    const viewer = await request(await buildApp({ session: null }))
      .get(`/api/jobs/job-status/${JOB_ID}`)
      .query({ key: 'share-key-0123456789abcdef' });

    for (const res of [owner, viewer]) {
      expect(res.status).toBe(200);
      expect(res.body.errorHistogram).toEqual(histogram);
      // The storage location of the export stays internal.
      expect(res.body).not.toHaveProperty('resultsCsvPath');
    }
  });
});

describe('owner-only actions', () => {
  it('a share key cannot cancel a job or delete its files', async () => {
    seedJob(JOB_ID, { status: 'training' });
    const app = await buildApp({ session: null });

    const cancel = await request(app)
      .delete(`/api/jobs/${JOB_ID}`)
      .query({ key: 'share-key-0123456789abcdef' });
    const deleteFiles = await request(app)
      .delete(`/api/jobs/${JOB_ID}/files`)
      .query({ key: 'share-key-0123456789abcdef' });

    expect(cancel.status).toBe(404);
    expect(deleteFiles.status).toBe(404);
    expect(jobs.get(JOB_ID)!.status).toBe('training');
    expect(mockFileDelete).not.toHaveBeenCalled();
  });

  it('the guest who owns a job can cancel it', async () => {
    seedJob(JOB_ID, { status: 'training', userId: 'guest-abc', ownerKind: 'guest' });
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });

    const res = await request(app).delete(`/api/jobs/${JOB_ID}`);

    expect(res.status).toBe(200);
    expect(jobs.get(JOB_ID)!.status).toBe('canceled');
  });
});

// ---- Job list --------------------------------------------------------------

describe('GET /api/jobs', () => {
  it("returns an empty list for a visitor with no identity and creates no session state", async () => {
    seedJob(JOB_ID);
    const session: Record<string, any> = { cookie: {} };
    const res = await request(await buildApp({ session })).get('/api/jobs');

    expect(res.status).toBe(200);
    expect(res.body).toEqual({ jobs: [] });
    expect(session.guestId).toBeUndefined();
  });

  it("lists only the caller's jobs, newest first, without result rows", async () => {
    seedJob(JOB_ID, { createdAt: new Date(Date.now() - 2 * DAY_MS), fileName: 'older.csv' });
    seedJob(OTHER_JOB_ID, { createdAt: new Date(Date.now() - 1 * DAY_MS), fileName: 'newer.csv' });
    seedJob('323e4567-e89b-42d3-a456-426614174000', { userId: 'user-999' });

    const res = await request(await buildApp({ user: { id: 'user-123' } })).get('/api/jobs');

    expect(res.status).toBe(200);
    expect(res.body.jobs.map((j: any) => j.fileName)).toEqual(['newer.csv', 'older.csv']);
    for (const job of res.body.jobs) {
      expect(job).not.toHaveProperty('outliers');
      expect(job).not.toHaveProperty('userId');
      expect(job).not.toHaveProperty('shareToken');
    }
  });

  it("drops a guest's jobs once they are past retention", async () => {
    seedJob(JOB_ID, { userId: 'guest-abc', ownerKind: 'guest' });
    seedJob(OTHER_JOB_ID, {
      userId: 'guest-abc',
      ownerKind: 'guest',
      createdAt: new Date(Date.now() - 8 * DAY_MS),
    });

    const res = await request(
      await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } }),
    ).get('/api/jobs');

    expect(res.body.jobs.map((j: any) => j.jobId)).toEqual([JOB_ID]);
    expect(typeof res.body.jobs[0].expiresAt).toBe('string');
  });

  it("shows an account's newest jobs even when it owns more than one page of them", async () => {
    // Firestore returns documents by id, which says nothing about age. The
    // two newest jobs get ids that sort after 600 older ones, so a query
    // that limits before sorting by date would never see them.
    for (let i = 0; i < 600; i += 1) {
      seedJob(`00000000-0000-4000-8000-${String(i).padStart(12, '0')}`, {
        createdAt: new Date(Date.now() - (30 + i) * DAY_MS),
        fileName: `old-${i}.csv`,
      });
    }
    seedJob('ffffffff-ffff-4fff-8fff-fffffffffff1', {
      createdAt: new Date(Date.now() - 2 * 60 * 1000),
      fileName: 'second-newest.csv',
    });
    seedJob('ffffffff-ffff-4fff-8fff-fffffffffff2', {
      createdAt: new Date(Date.now() - 60 * 1000),
      fileName: 'newest.csv',
    });

    const res = await request(await buildApp({ user: { id: 'user-123' } })).get('/api/jobs');

    expect(res.status).toBe(200);
    expect(res.body.jobs).toHaveLength(50);
    expect(res.body.jobs.slice(0, 3).map((j: any) => j.fileName)).toEqual([
      'newest.csv',
      'second-newest.csv',
      'old-0.csv',
    ]);
  });

  it("finds a guest's live job behind many expired ones", async () => {
    for (let i = 0; i < 600; i += 1) {
      seedJob(`00000000-0000-4000-8000-${String(i).padStart(12, '0')}`, {
        userId: 'guest-abc',
        ownerKind: 'guest',
        createdAt: new Date(Date.now() - 8 * DAY_MS),
      });
    }
    seedJob('ffffffff-ffff-4fff-8fff-fffffffffff1', {
      userId: 'guest-abc',
      ownerKind: 'guest',
      fileName: 'today.csv',
    });

    const res = await request(
      await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } }),
    ).get('/api/jobs');

    expect(res.body.jobs.map((j: any) => j.fileName)).toEqual(['today.csv']);
  });
});

// ---- Email notification request -------------------------------------------

describe('POST /api/jobs/:id/notify', () => {
  it('is unavailable unless email notifications are enabled', async () => {
    seedJob(JOB_ID, { status: 'training' });
    const app = await buildApp({ user: { id: 'user-123' } });

    const res = await request(app)
      .post(`/api/jobs/${JOB_ID}/notify`)
      .send({ email: 'me@example.com' });

    expect(res.status).toBe(404);
    expect(jobs.get(JOB_ID)!.notifyEmail).toBeUndefined();
  });

  it('records a pending request for the owner of a running job', async () => {
    mockEnv.EMAIL_NOTIFICATIONS_ENABLED = true;
    seedJob(JOB_ID, { status: 'training', userId: 'guest-abc', ownerKind: 'guest' });
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-abc' } });

    const res = await request(app)
      .post(`/api/jobs/${JOB_ID}/notify`)
      .send({ email: 'Me@Example.com' });

    expect(res.status).toBe(200);
    expect(res.body).toEqual({ success: true, notifyState: 'pending' });
    const doc = jobs.get(JOB_ID)!;
    expect(doc.notifyEmail).toBe('me@example.com');
    expect(doc.notifyState).toBe('pending');
  });

  it('refuses a non-owner, including a share-key holder', async () => {
    mockEnv.EMAIL_NOTIFICATIONS_ENABLED = true;
    seedJob(JOB_ID, { status: 'training' });
    const app = await buildApp({ session: { cookie: {}, guestId: 'guest-other' } });

    const res = await request(app)
      .post(`/api/jobs/${JOB_ID}/notify`)
      .query({ key: 'share-key-0123456789abcdef' })
      .send({ email: 'victim@example.com' });

    expect(res.status).toBe(404);
    expect(jobs.get(JOB_ID)!.notifyEmail).toBeUndefined();
  });

  it('answers 409 once the job has finished', async () => {
    mockEnv.EMAIL_NOTIFICATIONS_ENABLED = true;
    seedJob(JOB_ID, { status: 'complete' });
    const app = await buildApp({ user: { id: 'user-123' } });

    const res = await request(app)
      .post(`/api/jobs/${JOB_ID}/notify`)
      .send({ email: 'me@example.com' });

    expect(res.status).toBe(409);
    expect(jobs.get(JOB_ID)!.notifyEmail).toBeUndefined();
  });

  it('rejects an invalid address', async () => {
    mockEnv.EMAIL_NOTIFICATIONS_ENABLED = true;
    seedJob(JOB_ID, { status: 'training' });
    const app = await buildApp({ user: { id: 'user-123' } });

    for (const email of ['not-an-email', '', { $ne: '' }, 'a@b.c\r\nBcc: x@y.z']) {
      const res = await request(app).post(`/api/jobs/${JOB_ID}/notify`).send({ email });
      expect(res.status).toBe(400);
    }
    expect(jobs.get(JOB_ID)!.notifyEmail).toBeUndefined();
  });
});

// Sign-in moves a guest's jobs to the account. If that could not finish, the
// signed-in session carries the guest id until a later request finishes it.
describe('a guest claim left unfinished by sign-in', () => {
  const pendingSession = () => ({
    cookie: {},
    pendingGuestClaim: { guestId: 'guest-abc', userId: 'user-123', attempts: 1 },
  });
  const guestJob = { userId: 'guest-abc', ownerKind: 'guest' };

  it('is finished before the account lists its analyses', async () => {
    seedJob(JOB_ID, guestJob);
    const session: Record<string, any> = pendingSession();
    const app = await buildApp({ user: { id: 'user-123' }, session });

    const res = await request(app).get('/api/jobs');

    expect(res.status).toBe(200);
    expect(res.body.jobs.map((job: any) => job.jobId)).toEqual([JOB_ID]);
    expect(jobs.get(JOB_ID)!.userId).toBe('user-123');
    expect(jobs.get(JOB_ID)!.ownerKind).toBe('user');
    expect(session.pendingGuestClaim).toBeUndefined();
  });

  it('is finished before a job page is answered, so the owner is not told 404', async () => {
    seedJob(JOB_ID, guestJob);
    const app = await buildApp({ user: { id: 'user-123' }, session: pendingSession() });

    const res = await request(app).get(`/api/jobs/job-status/${JOB_ID}`);

    expect(res.status).toBe(200);
    expect(res.body.shareKey).toBeDefined(); // answered as the owner
  });

  it('gives nothing to a different account that ends up with the session', async () => {
    seedJob(JOB_ID, guestJob);
    const session: Record<string, any> = pendingSession();
    const app = await buildApp({ user: { id: 'user-other' }, session });

    const res = await request(app).get(`/api/jobs/job-status/${JOB_ID}`);

    expect(res.status).toBe(404);
    expect(jobs.get(JOB_ID)!.userId).toBe('guest-abc');
    expect(session.pendingGuestClaim).toBeUndefined();
  });

  it('without it, an account cannot read a guest job', async () => {
    seedJob(JOB_ID, guestJob);
    const app = await buildApp({ user: { id: 'user-123' } });

    const res = await request(app).get(`/api/jobs/job-status/${JOB_ID}`);

    expect(res.status).toBe(404);
    expect(jobs.get(JOB_ID)!.userId).toBe('guest-abc');
  });
});
