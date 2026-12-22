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
2. Exports the current commit with `git archive` and builds from that copy, so an untracked `.env`, key file or `node_modules` can never reach an image. Each build is started and then watched through its status; a build that does not end in `SUCCESS` stops the run before anything is deployed.
3. Builds and deploys the worker. The new worker accepts messages from the old server, so it goes first.
4. Builds the web server and deploys it with no traffic under the tag `candidate`.
5. Requests the home page, a sample file, `/api/config` and a deep link from the candidate URL. If any fails, traffic stays on the old revision and the script exits non-zero.
6. Moves traffic to the new revision, repeats the checks on the public address, and prints the rollback commands.
7. Checks that a push subscription still connects the upload topic to the worker (see [The push subscription](#the-push-subscription)). This step only reads. If the subscription is missing, the script prints the command that recreates it and exits with status 3; the two services are deployed all the same.

Service settings are kept as they are. To change a variable in the same run:

```bash
API_ENV_UPDATES=TRUST_PROXY_HOPS=1 scripts/deploy/deploy.sh
```

`WORKER_ENV_UPDATES` does the same for the worker. `WORKER_SECRET_UPDATES` takes `NAME=SECRET:VERSION` pairs and makes the worker read those variables from Secret Manager, so a secret's value never passes through the script or the service's settings (see [Email notifications](#email-notifications)).

Names and locations can be overridden with `PROJECT_ID`, `REGION`, `REPO`, `API_SERVICE`, `WORKER_SERVICE`, `PUBLIC_URL`, `TAG`, `TOPIC`, `PUSH_SUBSCRIPTION`, `PUSH_PATH` and `PUSH_SERVICE_ACCOUNT`.

## Permissions

Whoever runs the script (a person in Cloud Shell, or a service account) needs:

| Role | On | For |
|---|---|---|
| `roles/run.developer` | project | read the services and deploy revisions |
| `roles/iam.serviceAccountUser` | each service's runtime service account | deploy a revision that runs as it |
| `roles/cloudbuild.builds.editor` | project | start the image builds |
| `roles/iam.serviceAccountUser` | the account Cloud Build runs builds as | start a build that runs as it |
| `roles/serviceusage.serviceUsageConsumer` | project | call Cloud Build on the project's quota |
| `roles/storage.admin` | bucket `autoencoders-census_cloudbuild` | upload the build source |
| `roles/artifactregistry.reader` | repository `autoencoder-repo` | confirm the images exist |
| `roles/logging.viewer` | project | read build and service logs when something fails |
| `roles/pubsub.viewer` | project | check the push subscription (step 7) |

The build account is the project's default for Cloud Build, here the Compute Engine default service account; `gcloud builds list --limit=1 --format='value(serviceAccount)'` names it. Without the role on it, the first build is refused with `caller does not have permission to act as service account`, before anything is built or deployed. That account can usually change most of the project, so the role is a broad one to hand to an automated deployer; the alternative is that a project owner runs the script.

Reading the build log is optional. `gcloud builds submit` on its own waits by reading the log from the bucket Cloud Build writes it to, and reports an error when it may not read that bucket, whatever the build's result. The script starts each build, shows its log live where the account may read it, and takes the result from the build's status. In this project the logs go to the bucket `<project number>-global-cloudbuild-logs`, so an object-read role on the project is enough to see them; they are also in Cloud Logging under `resource.type="build"`.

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

- **Client address.** `TRUST_PROXY_HOPS` decides which address the rate limits count. The service log cannot show it: behind the custom domain Cloud Run records `0.0.0.0` as the remote address. Compare counters instead. From two machines with different public addresses, at the same time and without cookies, request `/api/jobs` a few times and read the `RateLimit-Remaining` response header. Each machine should count down by one per request of its own. If the two share one countdown, every visitor is being counted as one address: raise the value by one and redeploy with `API_ENV_UPDATES`. If a forged `X-Forwarded-For` header starts a fresh countdown, the value is too high. Checked on 2026-12-20 with the default of 1: separate countdowns, forged header ignored.
- **Logs.** The web server writes one JSON line per entry to standard output, which Cloud Run collects (`run.googleapis.com/stdout`, with `severity` set). Its runtime account needs no logging role.
- **One upload.** Upload a small CSV without signing in, wait for the results, open the share link in a private window, and download the CSV.

## Rolling back

The script prints these with the right revision names:

```bash
gcloud run services update-traffic api    --region=us-central1 --to-revisions=<previous>=100
gcloud run services update-traffic worker --region=us-central1 --to-revisions=<previous>=100
```

Job documents written by a newer version have extra fields that an older server ignores, so rolling back does not need a data change.

## Email notifications

Off unless `EMAIL_NOTIFICATIONS_ENABLED=true` is set on `api` and the worker has its mail settings. Production sends through Postmark (`notifications.py` lists every setting, including the SMTP alternative).

On in production since 2026-12-22. The first attempt, on 2026-12-20, was refused with `HTTP 403, Postmark error 1480` (see the table below): the Postmark account had an IP allowlist, which also covered this application's own server because that server had no ranges. The owner switched the account's allowlist off, and messages have gone through since. To switch email off again: `gcloud run services update api --region=us-central1 --update-env-vars=EMAIL_NOTIFICATIONS_ENABLED=false`. Deploys keep the setting.

### Switching it on

1. **Token.** Store the Postmark server's API token in Secret Manager and let the worker's runtime account read it. A Postmark server of its own keeps this application's activity and bounces apart from any other application's.

   ```bash
   P=autoencoders-census
   # Paste the token and press Enter: it is not echoed and not kept in the shell history.
   read -rs TOKEN && printf '%s' "$TOKEN" | gcloud secrets create POSTMARK_SERVER_TOKEN --project=$P --data-file=-; unset TOKEN
   gcloud secrets add-iam-policy-binding POSTMARK_SERVER_TOKEN --project=$P \
     --member=serviceAccount:ae-worker@$P.iam.gserviceaccount.com --role=roles/secretmanager.secretAccessor
   ```

2. **Sender.** `MAIL_FROM_ADDRESS` has to be on a domain verified in the Postmark account (its DKIM and Return-Path records in DNS), or be a confirmed sender signature. Under a domain that publishes a DMARC `reject` policy, as universities usually do, only a verified domain gets through.

3. **Worker, then the web server:**

   ```bash
   ONLY=worker \
   WORKER_SECRET_UPDATES=POSTMARK_SERVER_TOKEN=POSTMARK_SERVER_TOKEN:latest \
   WORKER_ENV_UPDATES=MAIL_FROM_ADDRESS=<sender address>,APP_BASE_URL=https://aletheia.stern.nyu.edu \
     scripts/deploy/deploy.sh
   ONLY=api API_ENV_UPDATES=EMAIL_NOTIFICATIONS_ENABLED=true scripts/deploy/deploy.sh
   ```

   `MAIL_FROM_NAME` (default `Aletheia`) and `MAIL_STREAM` (default `outbound`) are optional.

   To try it before visitors see the option, switch it on in a revision without traffic, run step 5 against the candidate address, then send traffic to it. Use a script that sends `Origin: https://aletheia.stern.nyu.edu`: a browser opening the candidate address gets 500 for the page's own files, because the server accepts only the public site's origin.

   ```bash
   gcloud run services update api --region=us-central1 --no-traffic --tag=candidate \
     --update-env-vars=EMAIL_NOTIFICATIONS_ENABLED=true
   gcloud run services update-traffic api --region=us-central1 --to-latest
   ```

4. **The scheduled sweep** below.

5. **One message.** Upload a file, ask for the email (`test@blackhole.postmarkapp.com` is accepted and discarded by Postmark, so no inbox is needed), and look for `Notification sent for job` in the worker log. In Postmark's activity the message carries the tag `analysis-ready`, with open and link tracking off.

### When a message is not sent

The worker log and the job's `notifyError` field carry the HTTP status and Postmark's error number, never the provider's text.

| Logged reason | Meaning |
|---|---|
| `HTTP 401, Postmark error 10` | The token is wrong or missing. |
| `HTTP 422, Postmark error 406` | The address is inactive in Postmark (it bounced before, or its owner reported a message as spam). Closed at once, not retried. |
| `HTTP 422, Postmark error 412` or `413` | The Postmark account is not approved to send yet; while approval is pending it sends only to the sender's own domain. |
| `HTTP 422`, another error number | Usually the sender: `MAIL_FROM_ADDRESS` is not verified in this Postmark account. Postmark's API documentation lists every number. |
| `HTTP 403, Postmark error 1480` | Postmark's IP allowlist: the server, or the account, accepts API sends only from listed address ranges, and the worker's outbound address is not one of them. Retrying does not help. See below. |
| `HTTP 403`, no error number | The request was refused before it reached Postmark's API. This has been seen from Cloud Run's shared outbound addresses. See below. |

Everything except 406 is tried three times, 2 and then 4 minutes apart, on the next sweeps.

For error 1480 there are two ways out, both on the Postmark side first. Ranges set on a Postmark server replace the account's ranges for that server, and a server with no ranges under an account with none is unrestricted, so a Postmark server of this application's own, without ranges, accepts requests from anywhere, but only while the account has none: check Account, then IP Allowlist, as well as the server's page. The API's refusal text names the address it saw, and `GET https://api.postmarkapp.com/server` with the token shows which server the token belongs to. Otherwise the worker needs a fixed outbound address (below) and that address has to be added to the allowlist. Cloud Run's shared outbound addresses cannot be listed. Postmark documents that the allowlist covers API sends only and not its SMTP endpoint; sending by SMTP to get past a restriction someone set on purpose is their decision to make, not a default.

If 403 keeps coming back, give the worker a fixed outbound address. These commands have not been tried on this project, and Cloud NAT and a reserved address are billed while they exist:

```bash
P=autoencoders-census; R=us-central1
gcloud compute addresses create aletheia-egress-ip --project=$P --region=$R
gcloud compute routers create aletheia-egress-router --project=$P --network=default --region=$R
gcloud compute routers nats create aletheia-egress-nat --project=$P --router=aletheia-egress-router --region=$R \
  --nat-external-ip-pool=aletheia-egress-ip --nat-all-subnet-ip-ranges
gcloud run services update worker --project=$P --region=$R --network=default --subnet=default --vpc-egress=all-traffic
```

### The scheduled sweep

Nothing runs on the worker between requests, so it sends due messages from inside a request, in two places:

- **At the end of each delivery.** This covers the job that just ran in the container.
- **On `POST /notifications/sweep`.** This runs no job; it sends whatever is due. It covers a job that finishes later on Vertex AI (`WORKER_MODE=vertex`) and a message left pending after a failed attempt, neither of which another upload is guaranteed to follow.

The second needs a caller: the Cloud Scheduler job `email-notification-sweep`, created on 2026-12-22 with these commands. Its first run can start a few minutes after it is created.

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
