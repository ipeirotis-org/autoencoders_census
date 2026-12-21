/**
 * Jobs API Routes - Handles the 3-step upload workflow:
 *
 * 1. POST /upload-url  - Generates a signed GCS URL for direct browser upload
 * 2. POST /start-job   - Creates Firestore doc + publishes Pub/Sub message to trigger worker
 * 3. GET /job-status/:id - Polls Firestore for job status and results
 *
 * Phase 4 additions:
 * 4. GET /:id/export    - CSV export with formula injection protection
 * 5. DELETE /:id        - Job cancellation with full resource cleanup
 * 6. DELETE /:id/files  - Manual file deletion for completed jobs
 *
 * Open-access additions:
 * 7. GET /              - The caller's own jobs (account or guest session)
 * 8. POST /:id/notify   - Ask for an email when the job finishes
 *
 * No account is needed. Every job is owned by a principal: a signed-in user
 * or a guest session (see middleware/identity.ts). Reads (status, export)
 * are open to the owner and to anyone holding the job's share key; writes
 * (cancel, delete, notify) are owner-only. See utils/jobAccess.ts.
 *
 * Flow: Frontend → (signed URL) → GCS → Pub/Sub → worker.py → Vertex AI → Firestore → Frontend polls
 */

import { Router } from "express";
import { GetSignedUrlConfig } from "@google-cloud/storage";
import { v4 as uuidv4 } from "uuid";
import { format } from 'fast-csv';
import {
  ensurePrincipal,
  getPrincipal,
  JOB_RETENTION_MS,
  type Principal,
} from '../middleware/identity';
import {
  uploadLimiter,
  uploadUrlLimiter,
  pollLimiter,
  downloadLimiter,
  notifyLimiter,
  guestUploadUrlIpLimiter,
  guestStartJobIpLimiter,
} from '../middleware/rateLimits';
import {
  validateJobId,
  validateUploadUrl,
  validateStartJob,
  validateNotifyRequest,
  VALID_MODEL_PRESETS,
  VALID_MODEL_TYPES,
} from '../middleware/validation';
import {
  generateShareToken,
  resolveJobAccess,
  shareKeyFromRequest,
  sanitizeDisplayFileName,
  toPublicJob,
  toJobSummary,
  jobCreatedAt,
  JOB_SUMMARY_FIELDS,
} from '../utils/jobAccess';
import { generateSafeFilename } from '../utils/fileValidation';
import { sanitizeFormulaInjection } from '../utils/csvSanitization';
import { MODEL_PRESETS } from '../utils/modelPresets';
import { MODEL_METHODS } from '../utils/modelMethods';
import { logger } from '../config/logger';
import { env } from '../config/env';
import { storage, firestore, pubsub } from '../config/gcp-clients';
import { cancelVertexAIJob } from '../services/vertexAi';
import { scanOwnedJobs } from '../services/jobQueries';
import { resumeGuestClaimMiddleware } from '../services/guestJobs';

/**
 * Returns true when a GCS delete error means "object already gone".
 * Treating already-deleted as success keeps cleanup idempotent.
 */
function isGcsNotFoundError(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false;
  const e = error as { code?: unknown };
  return e.code === 404 || e.code === 'ENOENT';
}

const router = Router();

// If sign-in could not move all of this browser's guest jobs to the account,
// finish that before any job is looked up, so the account's own analyses are
// not answered as missing. Does nothing for every other request.
router.use(resumeGuestClaimMiddleware);

// Configuration from validated environment variables (see config/env.ts).
const BUCKET_NAME = env.GCS_BUCKET_NAME;
const TOPIC_ID = env.PUBSUB_TOPIC_ID;

/**
 * Non-terminal job statuses that a same-owner start-job retry is allowed to
 * resume. Terminal statuses (complete, error, canceled) are excluded.
 */
const RESUMABLE_STATUSES = new Set([
  "queued",
  "processing",
  "training",
  "scoring",
]);

/** Statuses after which a job no longer changes. */
const TERMINAL_STATUSES = new Set(["complete", "error", "canceled"]);

/**
 * Largest upload accepted for processing. Matches `validate_csv(max_size_mb=100)`
 * in worker.py; checking here keeps the worker from downloading an oversized
 * object into memory before rejecting it.
 */
const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;

/** Most jobs returned by the "your analyses" list. */
const MAX_LISTED_JOBS = 50;

// 0. List Available Detection Methods & Model Presets (TASKS.md 3.2)
//
// Returns the metadata for the upload-time detection method selector and
// autoencoder model preset dropdown. Public endpoint (no auth) because
// (a) the frontend needs to render the controls cleanly and (b) the
// response is static catalog data with no per-user content. Mirrors
// `model.presets.list_presets()` and `model.presets.list_model_types()`.
//
// IMPORTANT: this MUST be registered before any `/:id` patterns so a
// future GET /:id route doesn't accidentally swallow it.
router.get("/presets", (_req, res) => {
  res.json({ presets: MODEL_PRESETS, methods: MODEL_METHODS });
});

// 0b. List the caller's own jobs (newest first).
//
// Works for both kinds of principal: a signed-in user sees the account's
// history from any device, a guest sees what this browser session started
// within the retention window. Visitors with no session get an empty list
// (and no session is created for them).
//
// All of the caller's jobs are read (summary fields only, so no outlier
// rows), then filtered and sorted in memory. Taking the newest only after
// the whole set is in hand matters: a `limit` on the query itself would cut
// by document id, and an owner with many jobs would be shown an arbitrary
// subset in which a new upload might be missing. See services/jobQueries.ts.
router.get("/", pollLimiter, async (req, res) => {
  const principal = getPrincipal(req);
  if (!principal) {
    return res.json({ jobs: [] });
  }
  try {
    const { docs, truncated } = await scanOwnedJobs(principal.id, JOB_SUMMARY_FIELDS);
    if (truncated) {
      logger.warn("Job list scan hit its cap; the newest jobs may be missing", {
        principalId: principal.id,
        scanned: docs.length,
      });
    }

    const now = Date.now();
    const jobs = docs
      .map((doc) => ({ id: doc.id, data: doc.data() || {} }))
      .filter(({ data }) => {
        if (principal.kind !== "guest") return true;
        const created = jobCreatedAt(data);
        return created !== null && now - created.getTime() <= JOB_RETENTION_MS;
      })
      .sort((a, b) => {
        const ta = jobCreatedAt(a.data)?.getTime() ?? 0;
        const tb = jobCreatedAt(b.data)?.getTime() ?? 0;
        return tb - ta;
      })
      .slice(0, MAX_LISTED_JOBS)
      .map(({ id, data }) => toJobSummary(id, data));

    res.json({ jobs });
  } catch (error) {
    logger.error("Error listing jobs", {
      error: error instanceof Error ? error.message : String(error),
      principalId: principal.id,
    });
    res.status(500).json({ error: "Failed to list jobs" });
  }
});

// 1. Get Signed URL for Upload
//
// Open to anonymous visitors: `ensurePrincipal` mints a guest identity in
// the session when nobody is signed in. The IP backstop runs first so a
// client that drops its cookie on every request cannot mint unlimited guest
// sessions.
router.post("/upload-url", guestUploadUrlIpLimiter, ensurePrincipal, uploadUrlLimiter, validateUploadUrl, async (req, res) => {
  try {
    const { filename, contentType } = req.body;
    const principal = (req as any).principal as Principal;
    const jobId = uuidv4();

    const gcsFileName = generateSafeFilename(principal.id);

    // V4 signed URLs include Content-Type in the canonical request.
    // Pass through the client's declared type so the PUT matches the signed URL.
    const signOptions: GetSignedUrlConfig = {
      version: "v4",
      action: "write",
      expires: Date.now() + 15 * 60 * 1000,
    };
    if (typeof contentType === 'string' && contentType.length > 0) {
      signOptions.contentType = contentType;
    }

    const [url] = await storage
      .bucket(BUCKET_NAME)
      .file(gcsFileName)
      .getSignedUrl(signOptions);

    res.json({ url, jobId, gcsFileName, originalFilename: filename });
  } catch (error) {
    logger.error("Error generating signed URL", {
      error: error instanceof Error ? error.message : String(error),
      userId: getPrincipal(req)?.id
    });
    res.status(500).json({ error: "Failed to generate upload URL" });
  }
});

// 2. Start Processing (Trigger Pub/Sub)
//
// The caller must be the principal that requested the upload URL. This
// route does not mint a guest identity: a guest reaching it without one
// has lost the session cookie from step 1, and a fresh identity could not
// own the uploaded file anyway.
router.post("/start-job", guestStartJobIpLimiter, uploadLimiter, validateStartJob, async (req, res) => {
  try {
    const { jobId, gcsFileName, modelPreset, modelType, responseTimeColumn } = req.body;
    const principal = getPrincipal(req);
    if (!principal) {
      return res.status(401).json({
        error:
          "Upload session not found. Your browser may be blocking cookies for this site. " +
          "Allow cookies or sign in, then upload the file again.",
      });
    }
    const userId = principal.id;

    // Authorization: ensure the caller owns the file path.
    const expectedPrefix = `uploads/${userId}/`;
    if (typeof gcsFileName !== 'string' || !gcsFileName.startsWith(expectedPrefix)) {
      logger.warn("start-job rejected: gcsFileName outside caller namespace", {
        jobId, userId, gcsFileName,
      });
      return res.status(403).json({ error: "Forbidden: file path does not belong to caller" });
    }

    // Confirm the upload landed and is within the size limit before
    // queueing work. The signed URL does not cap the upload size, so this
    // is where an oversized object is turned away (and removed).
    let fileSize: number | undefined;
    try {
      const [metadata] = await storage.bucket(BUCKET_NAME).file(gcsFileName).getMetadata();
      const size = Number(metadata?.size);
      if (Number.isFinite(size)) fileSize = size;
    } catch (metaErr) {
      if (isGcsNotFoundError(metaErr)) {
        return res.status(400).json({ error: "Uploaded file not found. Please upload it again." });
      }
      // A metadata hiccup should not block the job; the worker enforces
      // the same limit when it validates the CSV.
      logger.warn("start-job: could not read upload metadata", {
        jobId, userId, gcsFileName,
        error: metaErr instanceof Error ? metaErr.message : String(metaErr),
      });
    }
    if (fileSize !== undefined && fileSize > MAX_UPLOAD_BYTES) {
      try {
        await storage.bucket(BUCKET_NAME).file(gcsFileName).delete();
      } catch (deleteErr) {
        if (!isGcsNotFoundError(deleteErr)) {
          logger.warn("start-job: failed to delete oversized upload", {
            jobId, userId, gcsFileName,
            error: deleteErr instanceof Error ? deleteErr.message : String(deleteErr),
          });
        }
      }
      return res.status(413).json({ error: "File too large. The limit is 100 MB." });
    }

    // Detection method chosen via the UI selector ('autoencoder' or 'chow_liu').
    // Rolling-deploy compat: omit `modelType` from the Pub/Sub message when it
    // is the legacy default ('autoencoder') so an older worker/trainer image
    // parses cleanly during mixed-version deploys.
    const clientModelType =
      typeof modelType === 'string' && (VALID_MODEL_TYPES as readonly string[]).includes(modelType)
        ? modelType
        : undefined;
    const modelTypeForDoc = clientModelType ?? 'autoencoder';
    const modelTypeForMessage =
      clientModelType && clientModelType !== 'autoencoder' ? clientModelType : undefined;

    // TASKS.md 3.2: optional autoencoder preset chosen via the dropdown.
    // Chow-Liu is closed-form and has no neural-network size preset, so we
    // omit modelPreset from both the Firestore doc and Pub/Sub message when
    // modelTypeForDoc === 'chow_liu'.
    const clientPreset =
      modelTypeForDoc === 'autoencoder' &&
      typeof modelPreset === 'string' &&
      (VALID_MODEL_PRESETS as readonly string[]).includes(modelPreset)
        ? modelPreset
        : undefined;
    const presetForDoc = modelTypeForDoc === 'autoencoder' ? (clientPreset ?? 'auto') : undefined;
    const presetForMessage =
      modelTypeForDoc === 'autoencoder' && clientPreset && clientPreset !== 'auto'
        ? clientPreset
        : undefined;

    const messageJson: Record<string, unknown> = {
      jobId: jobId,
      bucket: BUCKET_NAME,
      file: gcsFileName,
    };
    if (modelTypeForMessage !== undefined) {
      messageJson.modelType = modelTypeForMessage;
    }
    if (presetForMessage !== undefined) {
      messageJson.modelPreset = presetForMessage;
    }
    if (responseTimeColumn !== undefined) {
      messageJson.responseTimeColumn = responseTimeColumn;
    }

    const dataBuffer = Buffer.from(JSON.stringify(messageJson));

    // Atomically claim the job ID. create() throws ALREADY_EXISTS if taken,
    // preventing overwrite of another user's job doc.
    // Status MUST be "queued" (matches worker JobStatus.QUEUED).
    let claimedExistingDoc = false;
    let existingStatus: string | undefined;
    try {
      const createdAt = new Date();
      const jobDoc: Record<string, unknown> = {
        status: "queued",
        createdAt,
        userId,
        ownerKind: principal.kind,
        gcsFileName,
        modelType: modelTypeForDoc,
        // Secret for share links (`/job/<id>?key=...`); see utils/jobAccess.ts.
        shareToken: generateShareToken(),
      };
      const displayName = sanitizeDisplayFileName(req.body.fileName);
      if (displayName) {
        jobDoc.fileName = displayName;
      }
      if (fileSize !== undefined) {
        jobDoc.fileSize = fileSize;
      }
      if (responseTimeColumn !== undefined) {
        jobDoc.responseTimeColumn = responseTimeColumn;
      }
      if (principal.kind === "guest") {
        // Guest jobs are kept for the retention window only. `expireAt` is
        // the field a Firestore TTL policy on the `jobs` collection group
        // deletes on; the API also stops serving the job at that point.
        jobDoc.expireAt = new Date(createdAt.getTime() + JOB_RETENTION_MS);
      }
      if (presetForDoc !== undefined) {
        // Persist the requested preset on the job doc so the frontend can
        // show "Autoencoder (medium · auto)" while running / complete.
        jobDoc.modelPresetRequested = presetForDoc;
      }
      await firestore.collection("jobs").doc(jobId).create(jobDoc);
    } catch (createErr: any) {
      if (createErr?.code !== 6) {
        throw createErr;
      }

      // Same-user retry recovery: reuse doc if owned by caller, non-terminal,
      // and targeting the same file and timing column. Retries must not
      // silently change which column the worker excludes from the model.
      const existingDoc = await firestore.collection("jobs").doc(jobId).get();
      const existing = existingDoc.exists ? existingDoc.data() : undefined;
      if (
        existing &&
        existing.userId === userId &&
        typeof existing.status === "string" &&
        RESUMABLE_STATUSES.has(existing.status) &&
        existing.gcsFileName === gcsFileName &&
        existing.responseTimeColumn === responseTimeColumn
      ) {
        claimedExistingDoc = true;
        existingStatus = existing.status;
        logger.info("start-job: reusing pre-existing non-terminal doc for retry", {
          jobId, userId, gcsFileName, existingStatus,
        });
      } else {
        logger.warn("start-job rejected: jobId already claimed", {
          jobId, userId,
          existingOwner: existing?.userId,
          existingStatus: existing?.status,
          existingGcsFileName: existing?.gcsFileName,
          requestedGcsFileName: gcsFileName,
        });
        return res.status(409).json({ error: "Job ID already exists" });
      }
    }

    // Publish only when useful. If the job is already past "queued", skip.
    const shouldPublish = !claimedExistingDoc || existingStatus === "queued";
    if (shouldPublish) {
      await pubsub.topic(TOPIC_ID).publishMessage({ data: dataBuffer });
    } else {
      logger.info("start-job: skipping republish for already-running job", {
        jobId, userId, existingStatus,
      });
    }

    res.json({
      success: true,
      message: claimedExistingDoc ? "Job re-enqueued" : "Job started",
    });
  } catch (error) {
    logger.error("Error starting job", {
      error: error instanceof Error ? error.message : String(error),
      jobId: req.body.jobId,
      userId: getPrincipal(req)?.id
    });
    res.status(500).json({ error: "Failed to start job" });
  }
});

// 3. Check Job Status
//
// Readable by the owner (account or guest session) and by anyone holding
// the share key. Every other caller gets the same 404 as a missing job.
// The response is an allowlisted view of the document (toPublicJob), never
// the raw document.
router.get("/job-status/:id", pollLimiter, validateJobId, async (req, res) => {
  try {
    const { id } = req.params;
    const doc = await firestore.collection("jobs").doc(id).get();

    if (!doc.exists) {
      return res.status(404).json({ status: "not_found" });
    }

    const data = doc.data();
    const access = resolveJobAccess(getPrincipal(req), data, shareKeyFromRequest(req));
    if (!data || !access) {
      return res.status(404).json({ status: "not_found" });
    }

    res.json(toPublicJob(id, data, access));
  } catch (error) {
    logger.error("Error checking status", {
      error: error instanceof Error ? error.message : String(error),
      jobId: req.params.id,
      userId: getPrincipal(req)?.id
    });
    res.status(500).json({ error: "Failed to check status" });
  }
});

// 4. Export Outlier Results as CSV
router.get("/:id/export", downloadLimiter, validateJobId, async (req, res) => {
  try {
    const { id } = req.params;
    const doc = await firestore.collection("jobs").doc(id).get();
    if (!doc.exists) return res.status(404).json({ error: 'Job not found' });

    const job = doc.data();
    // Same read rule as job-status: owner or share-key holder.
    if (!job || !resolveJobAccess(getPrincipal(req), job, shareKeyFromRequest(req))) {
      return res.status(404).json({ error: 'Job not found' });
    }
    if (job.status !== 'complete') {
      return res.status(400).json({ error: 'Job not complete' });
    }

    // Server-side expiry check.
    if (job.filesExpired) {
      return res.status(410).json({ error: 'Job files have expired and are no longer available for download' });
    }
    const createdAt = job.createdAt?.toDate ? job.createdAt.toDate() : new Date(job.createdAt);
    if (!(createdAt instanceof Date) || isNaN(createdAt.getTime())) {
      // Fail closed: invalid/missing timestamp treated as expired.
      return res.status(410).json({ error: 'Job files have expired and are no longer available for download' });
    }
    const cutoff = new Date();
    cutoff.setDate(cutoff.getDate() - 7);
    if (createdAt < cutoff) {
      return res.status(410).json({ error: 'Job files have expired and are no longer available for download' });
    }

    // Preferred path: stream the full per-row results CSV the worker wrote to
    // GCS (every uploaded row, each modelled column next to the value the
    // model expected, and the score). The worker escaped formula injection
    // in that file, so it is streamed as written. Jobs scored before this
    // existed have no resultsCsvPath and fall back to the listed rows below.
    //
    // The object name is derived from the job id, never read from the job
    // document, so a document can only ever point at its own export.
    if (job.resultsCsvPath === `results/${id}.csv`) {
      res.attachment(`results-${id}.csv`);
      res.type('text/csv');
      const gcsStream = storage.bucket(BUCKET_NAME).file(`results/${id}.csv`).createReadStream();
      gcsStream.on('error', (err) => {
        logger.error("Error streaming results CSV", {
          error: err instanceof Error ? err.message : String(err),
          jobId: id,
          userId: getPrincipal(req)?.id,
        });
        if (!res.headersSent) {
          res.status(500).json({ error: "Failed to export CSV" });
        } else {
          res.destroy();
        }
      });
      gcsStream.pipe(res);
      return;
    }

    const outliers = job.outliers || [];
    res.attachment(`outliers-${id}.csv`);

    // Outlier records separate user data (`data` sub-object) from system metadata.
    // Include reconstruction_error in export even if stored at top level only.
    const firstRow = outliers.length > 0 ? (outliers[0].data || outliers[0]) : {};
    const columnKeys: string[] = Object.keys(firstRow);
    if (!columnKeys.includes('reconstruction_error') && outliers.length > 0 && outliers[0].reconstruction_error != null) {
      columnKeys.push('reconstruction_error');
    }
    // Newer workers put row diagnostics alongside `data`. An individual row
    // can lack a timing value, so inspect all listed rows. Flat legacy rows
    // already include all their fields above.
    const signalKeys = ['straightlined', 'auto_rpr', 'response_seconds', 'time_percentile']
      .filter((key) => outliers.some((row: any) => row.data && row[key] !== undefined));
    const headers = [...columnKeys];
    for (const key of signalKeys) {
      // Keep both values if a survey already had a column with this name.
      let header = key;
      let suffix = 2;
      while (headers.includes(header)) header = `${key} (${suffix++})`;
      headers.push(header);
    }
    const sanitizedHeaders = headers.map((key) => String(sanitizeFormulaInjection(key)));

    const csvStream = format({ headers: sanitizedHeaders });
    csvStream.pipe(res);
    outliers.forEach((row: any) => {
      const rowData = row.data || row;
      const cells = columnKeys.map((key) =>
        key === 'reconstruction_error' ? rowData[key] ?? row[key] : rowData[key]
      );
      csvStream.write([...cells, ...signalKeys.map((key) => row[key])].map(sanitizeFormulaInjection));
    });
    csvStream.end();
  } catch (error) {
    logger.error("Error exporting CSV", {
      error: error instanceof Error ? error.message : String(error),
      jobId: req.params.id,
      userId: getPrincipal(req)?.id
    });
    res.status(500).json({ error: "Failed to export CSV" });
  }
});

// 5. Cancel Job with Full Resource Cleanup (transactional)
// Owner only (account or guest session); a share key does not grant this.
router.delete("/:id", validateJobId, async (req, res) => {
  const { id } = req.params;
  const userId = getPrincipal(req)?.id;
  if (!userId) return res.status(404).json({ error: 'Job not found' });
  const NON_CANCELABLE = new Set(['complete', 'error']);
  let gcsFileName: string | undefined;
  let vertexJobName: string | undefined;
  let alreadyCanceled = false;

  try {
    await firestore.runTransaction(async (tx) => {
      const docRef = firestore.collection("jobs").doc(id);
      const snap = await tx.get(docRef);
      if (!snap.exists) throw new Error('NOT_FOUND');
      const job = snap.data() || {};
      if (job.userId !== userId) throw new Error('NOT_FOUND');
      if (NON_CANCELABLE.has(job.status)) throw new Error(`TERMINAL:${job.status}`);

      gcsFileName = job.gcsFileName || job.gcsPath || job.file;
      vertexJobName = job.vertexJobName;

      if (job.status === 'canceled') {
        // Already canceled — skip the status write but proceed to retry cleanup.
        alreadyCanceled = true;
      } else {
        tx.update(docRef, { status: 'canceled', canceledAt: new Date() });
      }
    });
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    if (msg === 'NOT_FOUND') return res.status(404).json({ error: 'Job not found' });
    if (msg.startsWith('TERMINAL:')) {
      return res.status(409).json({
        error: `Cannot cancel job in terminal state: ${msg.slice('TERMINAL:'.length)}`,
      });
    }
    logger.error("Error canceling job (transaction)", { error: msg, jobId: id, userId });
    return res.status(500).json({ error: "Failed to cancel job" });
  }

  // Best-effort cleanup AFTER the canceled state is committed.
  let gcsCleanupFailed = false;
  try {
    if (gcsFileName) {
      await storage.bucket(BUCKET_NAME).file(gcsFileName).delete();
      logger.info('Deleted GCS file for canceled job', { jobId: id, file: gcsFileName });
    }
  } catch (error) {
    if (!isGcsNotFoundError(error)) {
      gcsCleanupFailed = true;
      logger.warn('Failed to delete GCS file', {
        jobId: id, file: gcsFileName,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  const vertexCancelOk = await cancelVertexAIJob(vertexJobName, id);
  logger.info('Job canceled successfully', { jobId: id, userId });

  if (gcsCleanupFailed || !vertexCancelOk) {
    return res.status(207).json({
      success: true,
      message: 'Job canceled but some cleanup failed. Resources may need manual attention.',
    });
  }
  res.json({ success: true, message: 'Job canceled and resources cleaned up' });
});

// 6. Manual File Deletion (completed/errored/canceled jobs)
// Owner only (account or guest session); a share key does not grant this.
router.delete("/:id/files", validateJobId, async (req, res) => {
  try {
    const { id } = req.params;
    const ownerId = getPrincipal(req)?.id;
    if (!ownerId) return res.status(404).json({ error: 'Job not found' });
    const doc = await firestore.collection("jobs").doc(id).get();
    if (!doc.exists) return res.status(404).json({ error: 'Job not found' });

    const job = doc.data();
    if (!job || job.userId !== ownerId) {
      return res.status(404).json({ error: 'Job not found' });
    }

    const DELETABLE_STATUSES = new Set(['complete', 'error', 'canceled']);
    if (!DELETABLE_STATUSES.has(job.status)) {
      return res.status(400).json({ error: 'Cannot delete files from running job. Cancel job first.' });
    }

    const gcsFileName = job.gcsFileName || job.gcsPath || job.file;
    let filesDeleted = 0;
    let uploadDeleteFailed = false;

    if (gcsFileName) {
      try {
        await storage.bucket(BUCKET_NAME).file(gcsFileName).delete();
        filesDeleted++;
      } catch (error) {
        if (isGcsNotFoundError(error)) {
          logger.info('GCS upload file already absent', { jobId: id, file: gcsFileName });
        } else {
          uploadDeleteFailed = true;
          logger.warn('Failed to delete GCS upload file', {
            jobId: id, file: gcsFileName,
            error: error instanceof Error ? error.message : String(error)
          });
        }
      }
    }

    // results/{id}.json (legacy) and results/{id}.csv (full per-row export the
    // worker now writes) are both cleaned up here.
    const resultFileNames = [`results/${id}.json`, `results/${id}.csv`];
    let resultDeleteFailed = false;
    for (const resultFileName of resultFileNames) {
      try {
        await storage.bucket(BUCKET_NAME).file(resultFileName).delete();
        filesDeleted++;
      } catch (error) {
        if (isGcsNotFoundError(error)) {
          logger.info('GCS result file already absent', { jobId: id, file: resultFileName });
        } else {
          resultDeleteFailed = true;
          logger.warn('Failed to delete GCS result file', {
            jobId: id, file: resultFileName,
            error: error instanceof Error ? error.message : String(error)
          });
        }
      }
    }

    if ((gcsFileName && uploadDeleteFailed) || resultDeleteFailed) {
      return res.status(502).json({
        error: 'Failed to delete one or more files from storage. Please retry.',
        filesDeleted,
      });
    }

    await firestore.collection("jobs").doc(id).update({
      filesExpired: true,
      filesDeletedAt: new Date()
    });

    res.json({ success: true, message: 'Files deleted successfully', filesDeleted });
  } catch (error) {
    logger.error("Error deleting job files", {
      error: error instanceof Error ? error.message : String(error),
      jobId: req.params.id,
      userId: getPrincipal(req)?.id
    });
    res.status(500).json({ error: "Failed to delete files" });
  }
});

// 8. Request an email when the job finishes
//
// Owner only. The API records the address and marks the request pending;
// the Python worker (notifications.py) sends one message when the job
// reaches a terminal state and then removes the address from the document.
// Disabled unless EMAIL_NOTIFICATIONS_ENABLED is set, because without a
// configured worker the request would never be fulfilled.
//
// The address is not verified. The message has fixed wording (no
// user-supplied text), one message is sent per job, and requests are rate
// limited per principal, which bounds what a visitor can make the service
// send to someone else's inbox.
router.post("/:id/notify", notifyLimiter, validateJobId, validateNotifyRequest, async (req, res) => {
  if (!env.EMAIL_NOTIFICATIONS_ENABLED) {
    return res.status(404).json({ error: 'Email notifications are not available' });
  }
  const { id } = req.params;
  const ownerId = getPrincipal(req)?.id;
  if (!ownerId) return res.status(404).json({ error: 'Job not found' });

  try {
    const docRef = firestore.collection("jobs").doc(id);
    // Transactional against the worker's status writes: a request is only
    // recorded while the job is still running. Once it has finished the
    // requester is already looking at the result, so there is nothing to send.
    const outcome = await firestore.runTransaction(
      async (tx): Promise<'ok' | 'not_found' | 'finished'> => {
        const snap = await tx.get(docRef);
        const job = snap.exists ? snap.data() : undefined;
        if (!job || job.userId !== ownerId) return 'not_found';
        if (TERMINAL_STATUSES.has(job.status)) return 'finished';
        tx.update(docRef, {
          notifyEmail: req.body.email,
          notifyState: 'pending',
          notifyRequestedAt: new Date(),
        });
        return 'ok';
      },
    );

    if (outcome === 'not_found') return res.status(404).json({ error: 'Job not found' });
    if (outcome === 'finished') {
      return res.status(409).json({ error: 'This job has already finished' });
    }
    res.json({ success: true, notifyState: 'pending' });
  } catch (error) {
    logger.error("Error recording notification request", {
      error: error instanceof Error ? error.message : String(error),
      jobId: id,
      userId: ownerId,
    });
    res.status(500).json({ error: "Failed to save notification request" });
  }
});

export const jobsRouter = router;
