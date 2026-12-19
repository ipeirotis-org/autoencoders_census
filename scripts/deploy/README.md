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
7. Checks that a push subscription still connects the upload topic to the worker (see [The push subscription](#the-push-subscription)). This step only reads. If the subscription is missing, the script prints the command that recreates it and exits with status 3; the two services are deployed all the same.

Service settings are kept as they are. To change a variable in the same run:

```bash
API_ENV_UPDATES=TRUST_PROXY_HOPS=1 scripts/deploy/deploy.sh
```

Names and locations can be overridden with `PROJECT_ID`, `REGION`, `REPO`, `API_SERVICE`, `WORKER_SERVICE`, `PUBLIC_URL`, `TAG`, `TOPIC`, `PUSH_SUBSCRIPTION`, `PUSH_PATH` and `PUSH_SERVICE_ACCOUNT`.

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
| `roles/pubsub.viewer` | project | check the push subscription (step 7) |

Recreating the push subscription needs two more: `roles/pubsub.editor` on the project, and `roles/iam.serviceAccountUser` on `ae-pubsub-pusher`, the account whose identity Pub/Sub presents to the worker.

## The push subscription

An upload becomes a message on the topic `job-upload-topic`. The push subscription `job-upload-topic-push` delivers it to the worker at `/pubsub/push`, signed as the service account `ae-pubsub-pusher`, which holds `roles/run.invoker` on the worker. Nothing else connects the two services: without the subscription the web server accepts uploads and they stay queued.

Pub/Sub deletes a subscription that has had no activity for 31 days unless it was created with `--expiration-period=never`, and a quiet month is normal for a demo. On 2026-12-19 the topic had no subscription at all: neither this one nor the pull subscription `job-upload-topic-sub` that `worker.py` uses for local development.

To recreate it (the deploy script prints the same command with the worker's address filled in):

```bash
P=autoencoders-census
WORKER_URL=$(gcloud run services describe worker --project=$P --region=us-central1 --format='value(status.url)')
gcloud pubsub subscriptions create job-upload-topic-push \
  --project=$P --topic=job-upload-topic \
  --push-endpoint=$WORKER_URL/pubsub/push \
  --push-auth-service-account=ae-pubsub-pusher@$P.iam.gserviceaccount.com \
  --push-auth-token-audience=$WORKER_URL \
  --ack-deadline=600 --expiration-period=never
```

For local development with `worker.py`:

```bash
gcloud pubsub subscriptions create job-upload-topic-sub \
  --project=autoencoders-census --topic=job-upload-topic --ack-deadline=600 --expiration-period=never
```

Each subscription receives every upload, so with both in place a local worker and the Cloud Run worker are handed the same job. The claim on the job document lets only one of them run it, but create the local one only when you need it.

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

Off unless `EMAIL_NOTIFICATIONS_ENABLED=true` is set on `api` and the `SMTP_*`, `EMAIL_FROM` and `APP_BASE_URL` variables are set on `worker` (password through Secret Manager).

Nothing runs on the worker between requests, so it sends due messages from inside a request, in two places:

- **At the end of each delivery.** This covers the job that just ran in the container.
- **On `POST /notifications/sweep`.** This runs no job; it sends whatever is due. It covers a job that finishes later on Vertex AI (`WORKER_MODE=vertex`) and a message left pending after a failed attempt, neither of which another upload is guaranteed to follow.

The second needs a caller. When email is switched on, create a Cloud Scheduler job for it. The Cloud Scheduler API was not enabled in the project on 2026-12-19, and this job has not been created or tried:

```bash
P=autoencoders-census
WORKER_URL=$(gcloud run services describe worker --project=$P --region=us-central1 --format='value(status.url)')
gcloud services enable cloudscheduler.googleapis.com --project=$P
gcloud scheduler jobs create http email-notification-sweep \
  --project=$P --location=us-central1 --schedule='*/5 * * * *' \
  --uri=$WORKER_URL/notifications/sweep --http-method=POST \
  --oidc-service-account-email=ae-pubsub-pusher@$P.iam.gserviceaccount.com \
  --oidc-token-audience=$WORKER_URL
```

The worker answers 204 when the sweep ran (or email is off) and 500 when it could not, so a failing mail setup shows in the job's run history. Sweeps may overlap: each message is claimed in a transaction before it is sent.
