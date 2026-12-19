#!/usr/bin/env bash
# Build and roll out the two Cloud Run services behind the web app:
#
#   api     Express server + built React app   (frontend/Dockerfile)
#   worker  Pub/Sub push worker                (Dockerfile.worker)
#
# Images are built by Cloud Build from a clean export of the current commit,
# so nothing untracked (a local .env, a key file, node_modules) can reach an
# image. Existing service settings (environment variables, secrets, service
# account, sizing) are kept: only the image changes, plus any variables named
# in API_ENV_UPDATES / WORKER_ENV_UPDATES.
#
# Order: worker first, then the web server. The new worker accepts the old
# server's messages; the new server sends fields the old worker ignores.
#
# The web server's new revision gets no traffic until it has answered a few
# requests on its own tagged URL.
#
# Usage:
#   scripts/deploy/deploy.sh                 # build + deploy both services
#   DRY_RUN=1 scripts/deploy/deploy.sh       # print the commands only
#   ONLY=api scripts/deploy/deploy.sh        # one service (api | worker)
#   API_ENV_UPDATES=TRUST_PROXY_HOPS=1 scripts/deploy/deploy.sh
#
# See scripts/deploy/README.md for the permissions this needs and for rollback.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-autoencoders-census}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-autoencoder-repo}"
API_SERVICE="${API_SERVICE:-api}"
WORKER_SERVICE="${WORKER_SERVICE:-worker}"
PUBLIC_URL="${PUBLIC_URL:-https://aletheia.stern.nyu.edu}"
ONLY="${ONLY:-both}"
DRY_RUN="${DRY_RUN:-0}"
API_ENV_UPDATES="${API_ENV_UPDATES:-}"
WORKER_ENV_UPDATES="${WORKER_ENV_UPDATES:-}"

case "$ONLY" in both|api|worker) ;; *) echo "ONLY must be api, worker or both" >&2; exit 2 ;; esac

cd "$(git rev-parse --show-toplevel)"
if [ -n "$(git status --porcelain)" ]; then
  echo "Refusing to deploy: the working tree has uncommitted changes." >&2
  echo "Images are built from the current commit, so those changes would be left out." >&2
  exit 1
fi

COMMIT="$(git rev-parse --short=12 HEAD)"
TAG="${TAG:-$COMMIT}"
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}"
API_IMAGE="${REGISTRY}/api:${TAG}"
WORKER_IMAGE="${REGISTRY}/worker:${TAG}"
GCLOUD=(gcloud --project="$PROJECT_ID" --quiet)

say() { printf '\n== %s\n' "$*"; }
run() {
  printf '+'; printf ' %q' "$@"; printf '\n'
  if [ "$DRY_RUN" != "1" ]; then "$@"; fi
}

want() { [ "$ONLY" = both ] || [ "$ONLY" = "$1" ]; }

# Current state of a service as JSON. Failing here (wrong name, wrong region,
# no permission) stops the run before any build.
service_json() {
  "${GCLOUD[@]}" run services describe "$1" --region="$REGION" --format=json
}

# field <python expression over d>: read one value from service JSON on stdin.
field() {
  python3 -c 'import json, sys
d = json.load(sys.stdin)
print(eval(sys.argv[1], {"d": d}) or "")' "$1"
}

REVISION='d["status"].get("latestReadyRevisionName")'
IMAGE='d["spec"]["template"]["spec"]["containers"][0].get("image")'
RUNS_AS='d["spec"]["template"]["spec"].get("serviceAccountName")'
CANDIDATE='next((t.get("url") for t in d["status"].get("traffic", []) if t.get("tag") == "candidate"), "")'

fetch() {  # fetch <url> <expected text>
  local body
  body="$(curl -fsS --max-time 30 "$1")" || { echo "FAILED: $1" >&2; return 1; }
  case "$body" in *"$2"*) echo "ok: $1" ;; *) echo "FAILED: $1 did not contain '$2'" >&2; return 1 ;; esac
}

smoke() {  # smoke <base url>
  fetch "$1/" '<div id="root">'
  fetch "$1/samples/index.json" '"samples"'
  fetch "$1/api/config" '"retentionDays"'
  fetch "$1/sample/yrbs-2017" '<div id="root">'
}

say "Commit ${COMMIT}, tag ${TAG}, project ${PROJECT_ID}, region ${REGION}"

PREVIOUS_API=""; PREVIOUS_WORKER=""
if [ "$DRY_RUN" != "1" ]; then
  if want worker; then
    state="$(service_json "$WORKER_SERVICE")"
    PREVIOUS_WORKER="$(field "$REVISION" <<<"$state")"
    echo "worker: revision ${PREVIOUS_WORKER}, image $(field "$IMAGE" <<<"$state"), runs as $(field "$RUNS_AS" <<<"$state")"
  fi
  if want api; then
    state="$(service_json "$API_SERVICE")"
    PREVIOUS_API="$(field "$REVISION" <<<"$state")"
    echo "api:    revision ${PREVIOUS_API}, image $(field "$IMAGE" <<<"$state"), runs as $(field "$RUNS_AS" <<<"$state")"
  fi
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
say "Exporting commit ${COMMIT} to a clean directory"
git archive HEAD | tar -x -C "$WORK"
# The export holds tracked files only, so the web server upload needs nothing
# left out. An empty .gcloudignore says so; without one gcloud would apply
# frontend/.gitignore. (frontend/.dockerignore still applies inside the build,
# and the worker upload keeps the repository's own .gcloudignore.)
: > "$WORK/frontend/.gcloudignore"

if want worker; then
  say "Building the worker image"
  run "${GCLOUD[@]}" builds submit "$WORK" \
    --config="$WORK/cloudbuild.worker.yaml" --substitutions="_IMAGE=${WORKER_IMAGE}"

  say "Deploying the worker"
  worker_args=(run deploy "$WORKER_SERVICE" --region="$REGION" --image="$WORKER_IMAGE")
  [ -n "$WORKER_ENV_UPDATES" ] && worker_args+=(--update-env-vars="$WORKER_ENV_UPDATES")
  run "${GCLOUD[@]}" "${worker_args[@]}"
fi

if want api; then
  say "Building the web server image"
  run "${GCLOUD[@]}" builds submit "$WORK/frontend" --tag="$API_IMAGE"

  say "Deploying the web server without traffic"
  api_args=(run deploy "$API_SERVICE" --region="$REGION" --image="$API_IMAGE" --no-traffic --tag=candidate)
  [ -n "$API_ENV_UPDATES" ] && api_args+=(--update-env-vars="$API_ENV_UPDATES")
  run "${GCLOUD[@]}" "${api_args[@]}"

  if [ "$DRY_RUN" != "1" ]; then
    say "Checking the new revision on its own URL"
    CANDIDATE_URL="$(service_json "$API_SERVICE" | field "$CANDIDATE")"
    if [ -z "$CANDIDATE_URL" ]; then
      echo "Could not read the candidate URL; traffic was NOT moved." >&2
      exit 1
    fi
    if ! smoke "$CANDIDATE_URL"; then
      echo "The new revision failed its checks; traffic was NOT moved." >&2
      echo "Visitors are still served by ${PREVIOUS_API}." >&2
      exit 1
    fi
  fi

  say "Sending traffic to the new revision"
  run "${GCLOUD[@]}" run services update-traffic "$API_SERVICE" --region="$REGION" --to-latest

  if [ "$DRY_RUN" != "1" ]; then
    say "Checking ${PUBLIC_URL}"
    smoke "$PUBLIC_URL" || echo "The public address failed a check. Roll back with the command below." >&2
  fi
fi

say "Done. To roll back:"
[ -n "$PREVIOUS_API" ] && echo "  gcloud run services update-traffic ${API_SERVICE} --project=${PROJECT_ID} --region=${REGION} --to-revisions=${PREVIOUS_API}=100"
[ -n "$PREVIOUS_WORKER" ] && echo "  gcloud run services update-traffic ${WORKER_SERVICE} --project=${PROJECT_ID} --region=${REGION} --to-revisions=${PREVIOUS_WORKER}=100"
exit 0
