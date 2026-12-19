# Deploying the web app

Production is two Cloud Run services in project `autoencoders-census`, region `us-central1`:

| Service | What it runs | Image built from |
|---|---|---|
| `api` | Express server and the built React app; public, mapped to `aletheia.stern.nyu.edu` | `frontend/Dockerfile` |
| `worker` | `worker_http.py`, called by the Pub/Sub push subscription `job-upload-topic-push`; private, scales to zero | `Dockerfile.worker` via `cloudbuild.worker.yaml` |

```bash
scripts/deploy/deploy.sh                 # build both images from the current commit and roll them out
DRY_RUN=1 scripts/deploy/deploy.sh       # print the commands without running them
ONLY=api scripts/deploy/deploy.sh        # one service only (api | worker)
```

What the script does, in order:

1. Refuses to run with uncommitted changes, then reads the current state of each service. A wrong name, region or missing permission stops it here, before any build.
2. Exports the current commit with `git archive` and builds from that copy, so an untracked `.env`, key file or `node_modules` can never reach an image.
3. Builds and deploys the worker. The new worker accepts messages from the old server, so it goes first.
4. Builds the web server and deploys it with no traffic under the tag `candidate`.
5. Requests the home page, a sample file, `/api/config` and a deep link from the candidate URL. If any fails, traffic stays on the old revision and the script exits non-zero.
6. Moves traffic to the new revision, repeats the checks on the public address, and prints the rollback commands.

Service settings are kept as they are. To change a variable in the same run:

```bash
API_ENV_UPDATES=TRUST_PROXY_HOPS=1 scripts/deploy/deploy.sh
```

Names and locations can be overridden with `PROJECT_ID`, `REGION`, `REPO`, `API_SERVICE`, `WORKER_SERVICE`, `PUBLIC_URL` and `TAG`.

## Permissions

Whoever runs the script (a person in Cloud Shell, or a service account) needs:

| Role | On | For |
|---|---|---|
| `roles/run.developer` | project | read the services and deploy revisions |
| `roles/iam.serviceAccountUser` | each service's runtime service account | deploy a revision that runs as it |
| `roles/cloudbuild.builds.editor` | project | start the image builds |
| `roles/serviceusage.serviceUsageConsumer` | project | call Cloud Build on the project's quota |
| `roles/storage.admin` | bucket `autoencoders-census_cloudbuild` | upload the build source |
| `roles/artifactregistry.reader` | repository `autoencoder-repo` | confirm the images exist |
| `roles/logging.viewer` | project | read build and service logs when something fails |

## After a deploy

- **Client address.** `TRUST_PROXY_HOPS` decides which address the rate limits count. Make one request from a known address, then find it in the `api` service log. If the logged address is Google's instead of yours, raise the value by one and redeploy with `API_ENV_UPDATES`.
- **One upload.** Upload a small CSV without signing in, wait for the results, open the share link in a private window, and download the CSV.

## Rolling back

The script prints these with the right revision names:

```bash
gcloud run services update-traffic api    --region=us-central1 --to-revisions=<previous>=100
gcloud run services update-traffic worker --region=us-central1 --to-revisions=<previous>=100
```

Job documents written by a newer version have extra fields that an older server ignores, so rolling back does not need a data change.

## Email notifications

Off unless `EMAIL_NOTIFICATIONS_ENABLED=true` is set on `api` and the `SMTP_*`, `EMAIL_FROM` and `APP_BASE_URL` variables are set on `worker` (password through Secret Manager). The push worker sends due messages at the end of each delivery, since nothing runs between requests. A job that finishes on Vertex AI is emailed when the next job is delivered.
