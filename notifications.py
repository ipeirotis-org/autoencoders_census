"""
Email notifications for finished jobs.

The web UI lets anyone waiting on an analysis leave an email address
("email me when it's ready"). The Express API only records the request on
the job document:

    notifyEmail:       the address
    notifyState:       "pending"
    notifyRequestedAt: server timestamp

This module is the sending side. The worker runs :func:`run_notifier` in a
background thread. It polls Firestore for jobs whose ``notifyState`` is
``pending`` and, once a job reaches a terminal status, sends one message with
a link back to the results page.

Why polling Firestore rather than hooking the worker's own completion code:
in Vertex mode the worker only dispatches the training job and never sees it
finish (the trainer container writes the result). Watching the job document
covers both modes with one code path.

Delivery rules:

* A job is claimed in a transaction (``pending`` -> ``sending``) before the
  message goes out, so several worker instances never send the same email.
* The address is deleted from the job document as soon as the request is
  resolved (sent, failed, skipped or expired). We keep it only as long as
  we need it.
* The message text is fixed. Nothing the uploader typed (file name, column
  names) is ever put in it, so the feature cannot be used to send arbitrary
  content to a third party's inbox.
* The link carries the job's share key, so it opens the results without a
  login and from any device.

Configuration (all read from the environment; the notifier stays off unless
SMTP_HOST, EMAIL_FROM and APP_BASE_URL are all set):

    SMTP_HOST            SMTP server host
    SMTP_PORT            default 587
    SMTP_SECURITY        "starttls" (default), "ssl" or "none"
    SMTP_USERNAME        optional
    SMTP_PASSWORD        optional
    EMAIL_FROM           From header, e.g. "Aletheia <noreply@example.org>"
    APP_BASE_URL         public URL of the web app, e.g. https://example.org
    NOTIFY_POLL_SECONDS  default 30
"""

from __future__ import annotations

import logging
import os
import re
import smtplib
import ssl
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr
from typing import Callable, Optional
from urllib.parse import quote

from google.cloud import firestore

logger = logging.getLogger(__name__)

# Notification states stored in jobs/<id>.notifyState. "pending" is written
# by the API; everything else is written here.
STATE_PENDING = "pending"
STATE_SENDING = "sending"
STATE_SENT = "sent"
STATE_FAILED = "failed"
STATE_SKIPPED = "skipped"
STATE_EXPIRED = "expired"

# Job statuses that end a run. Only the first two produce an email.
STATUS_COMPLETE = "complete"
STATUS_ERROR = "error"
STATUS_CANCELED = "canceled"

MAX_ATTEMPTS = 3
# After a failed attempt, wait this long times the number of attempts made
# before trying again, so a brief SMTP outage does not burn every attempt.
RETRY_BACKOFF = timedelta(minutes=2)
# A claim older than this is treated as abandoned (the worker died between
# claiming and sending) and may be claimed again.
STALE_CLAIM = timedelta(minutes=10)
# A request for a job that never finishes is dropped after this long, so an
# address is not kept around indefinitely for a stuck job.
MAX_WAIT = timedelta(hours=24)
# Must match JOB_RETENTION_DAYS in frontend/server/middleware/identity.ts:
# share links stop working this long after the job was created.
LINK_RETENTION = timedelta(days=7)
# Candidates are read in pages of this size until none are left, so requests
# that are still waiting can never crowd out ones that are ready.
PAGE_SIZE = 100
# The fields decide() reads. The scan fetches only these, so a pass does not
# download the outlier rows of every finished job with a request outstanding.
DECISION_FIELDS = (
    "status",
    "createdAt",
    "notifyState",
    "notifyEmail",
    "notifyAttempts",
    "notifyClaimedAt",
    "notifyRequestedAt",
)
DEFAULT_POLL_SECONDS = 30
SMTP_TIMEOUT_SECONDS = 20

# Deliberately strict: one address, no display name, no whitespace or
# control characters (which also rules out header injection).
_EMAIL_RE = re.compile(r"^[^\s@<>\",;:\\]+@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\.[A-Za-z]{2,}$")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SHARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


@dataclass(frozen=True)
class NotifierConfig:
    smtp_host: str
    smtp_port: int
    smtp_security: str
    smtp_username: Optional[str]
    smtp_password: Optional[str]
    email_from: str
    app_base_url: str
    poll_seconds: float = DEFAULT_POLL_SECONDS


def load_config(environ=None) -> Optional[NotifierConfig]:
    """
    Build the notifier configuration from the environment.

    Returns None when email is not configured, which is the normal state for
    local development. Raises ValueError when it is configured but invalid,
    so a typo fails loudly at startup instead of silently dropping emails.
    """
    env = os.environ if environ is None else environ
    host = (env.get("SMTP_HOST") or "").strip()
    sender = (env.get("EMAIL_FROM") or "").strip()
    base_url = (env.get("APP_BASE_URL") or "").strip().rstrip("/")

    if not host and not sender:
        return None
    missing = [
        name
        for name, value in (("SMTP_HOST", host), ("EMAIL_FROM", sender), ("APP_BASE_URL", base_url))
        if not value
    ]
    if missing:
        raise ValueError(
            "Email notifications are partly configured; missing " + ", ".join(missing)
        )
    if not re.match(r"^https?://[^\s/]+", base_url):
        raise ValueError("APP_BASE_URL must be an http(s) URL")
    if "\n" in sender or "\r" in sender:
        raise ValueError("EMAIL_FROM must be a single line")

    security = (env.get("SMTP_SECURITY") or "starttls").strip().lower()
    if security not in ("starttls", "ssl", "none"):
        raise ValueError("SMTP_SECURITY must be starttls, ssl or none")

    try:
        port = int(env.get("SMTP_PORT") or (465 if security == "ssl" else 587))
        poll = float(env.get("NOTIFY_POLL_SECONDS") or DEFAULT_POLL_SECONDS)
    except ValueError as exc:
        raise ValueError("SMTP_PORT and NOTIFY_POLL_SECONDS must be numbers") from exc

    return NotifierConfig(
        smtp_host=host,
        smtp_port=port,
        smtp_security=security,
        smtp_username=(env.get("SMTP_USERNAME") or "").strip() or None,
        smtp_password=env.get("SMTP_PASSWORD") or None,
        email_from=sender,
        app_base_url=base_url,
        poll_seconds=max(5.0, poll),
    )


def is_valid_recipient(address) -> bool:
    return isinstance(address, str) and len(address) <= 254 and bool(_EMAIL_RE.match(address))


def _as_datetime(value) -> Optional[datetime]:
    """Firestore hands back timezone-aware datetimes; tolerate ISO strings."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def results_url(config: NotifierConfig, job_id: str, job: dict) -> Optional[str]:
    """Link to the results page, or None when the job cannot be linked."""
    share_key = job.get("shareToken")
    if not _JOB_ID_RE.match(job_id or ""):
        return None
    if not isinstance(share_key, str) or not _SHARE_KEY_RE.match(share_key):
        return None
    return f"{config.app_base_url}/job/{quote(job_id, safe='')}?key={quote(share_key, safe='')}"


def build_message(config: NotifierConfig, job_id: str, job: dict, recipient: str) -> EmailMessage:
    """
    Compose the notification. The wording is fixed on purpose: see the
    module docstring.
    """
    url = results_url(config, job_id, job)
    if url is None:
        raise ValueError("job has no usable share link")

    failed = job.get("status") == STATUS_ERROR
    created = _as_datetime(job.get("createdAt"))
    until = None
    if created:
        expires = created + LINK_RETENTION
        until = f"{expires:%B} {expires.day}, {expires.year}"

    if failed:
        subject = "Your Aletheia analysis could not be completed"
        lead = (
            "The analysis you started on Aletheia stopped with an error. "
            "The page below explains what went wrong and how to fix the file."
        )
    else:
        subject = "Your Aletheia analysis is ready"
        lead = (
            "The analysis you started on Aletheia has finished. "
            "The page below lists the rows that stood out and the columns that drove each one."
        )

    link_note = f"This link works until {until}." if until else "This link works for 7 days."
    footer = (
        "You are receiving this one message because this address was entered on Aletheia "
        "to be told when an analysis finished. No account was created, and the address is "
        "deleted from our records once this message has been sent. If you did not ask for "
        "this, you can ignore it."
    )

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = config.email_from
    message["To"] = recipient
    message["Date"] = formatdate(localtime=False)
    sender_domain = parseaddr(config.email_from)[1].rpartition("@")[2] or None
    message["Message-ID"] = make_msgid(domain=sender_domain)
    message["Auto-Submitted"] = "auto-generated"
    message.set_content(f"{lead}\n\n{url}\n\n{link_note}\n\n{footer}\n")
    message.add_alternative(
        "<!doctype html><html><body style=\"font-family:system-ui,-apple-system,'Segoe UI',sans-serif;"
        "color:#1f2937;line-height:1.5\">"
        f"<p>{lead}</p>"
        f"<p><a href=\"{url}\">Open the results</a></p>"
        f"<p style=\"color:#4b5563\">{link_note}</p>"
        f"<p style=\"color:#6b7280;font-size:13px\">{footer}</p>"
        "</body></html>",
        subtype="html",
    )
    return message


def send_email(config: NotifierConfig, message: EmailMessage) -> None:
    """Deliver one message over SMTP. Raises on any failure."""
    context = ssl.create_default_context()
    if config.smtp_security == "ssl":
        client = smtplib.SMTP_SSL(
            config.smtp_host, config.smtp_port, timeout=SMTP_TIMEOUT_SECONDS, context=context
        )
    else:
        client = smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=SMTP_TIMEOUT_SECONDS)
    with client:
        if config.smtp_security == "starttls":
            client.starttls(context=context)
        if config.smtp_username:
            client.login(config.smtp_username, config.smtp_password or "")
        client.send_message(message)


def decide(job: dict, now: datetime):
    """
    Decide what to do with one job that has a notification outstanding.

    Pure function so the rules can be tested without Firestore. Returns
    ``(action, updates)`` where action is one of:

    * ``"send"``  - claim it (apply ``updates``) and send the message
    * ``"close"`` - nothing to send; apply ``updates`` to resolve the request
    * ``"wait"``  - leave it alone for now (``updates`` is None)
    * ``"none"``  - no longer ours to handle (``updates`` is None)
    """
    state = job.get("notifyState")
    if state == STATE_SENDING:
        claimed = _as_datetime(job.get("notifyClaimedAt"))
        if claimed is not None and now - claimed < STALE_CLAIM:
            return "none", None
    elif state != STATE_PENDING:
        return "none", None

    def close(final_state: str):
        return "close", {
            "notifyState": final_state,
            "notifyEmail": firestore.DELETE_FIELD,
            "notifyResolvedAt": now,
        }

    status = job.get("status")
    if status == STATUS_CANCELED:
        return close(STATE_SKIPPED)

    if status not in (STATUS_COMPLETE, STATUS_ERROR):
        requested = _as_datetime(job.get("notifyRequestedAt")) or _as_datetime(job.get("createdAt"))
        if requested is not None and now - requested > MAX_WAIT:
            return close(STATE_EXPIRED)
        return "wait", None

    if not is_valid_recipient(job.get("notifyEmail")):
        return close(STATE_FAILED)

    attempts = job.get("notifyAttempts")
    attempts = attempts if isinstance(attempts, int) and attempts >= 0 else 0
    if attempts >= MAX_ATTEMPTS:
        return close(STATE_FAILED)
    if attempts > 0:
        last_try = _as_datetime(job.get("notifyClaimedAt"))
        if last_try is not None and now - last_try < RETRY_BACKOFF * attempts:
            return "wait", None

    return "send", {
        "notifyState": STATE_SENDING,
        "notifyClaimedAt": now,
        "notifyAttempts": attempts + 1,
    }


@firestore.transactional
def _claim(transaction, job_ref, now: datetime):
    """Read the job and apply :func:`decide` atomically."""
    snapshot = job_ref.get(transaction=transaction)
    if not snapshot.exists:
        return "none", None
    job = snapshot.to_dict() or {}
    action, updates = decide(job, now)
    if updates:
        transaction.update(job_ref, updates)
        job = {**job, **{k: v for k, v in updates.items() if v is not firestore.DELETE_FIELD}}
    return action, job


def _candidates(db, page_size: int = PAGE_SIZE):
    """
    Every job document with a notification outstanding, without duplicates.

    Reads all of them, a page at a time, ordered by document id with a cursor.
    A fixed-size window would keep returning the same documents while their
    jobs are still running and never reach finished jobs sorted after them.
    Equality on one field ordered by document id needs no composite index.
    Each snapshot carries only DECISION_FIELDS.
    """
    seen = set()
    for state in (STATE_PENDING, STATE_SENDING):
        cursor = None
        while True:
            query = (
                db.collection("jobs")
                .where(filter=firestore.FieldFilter("notifyState", "==", state))
                .select(list(DECISION_FIELDS))
                .order_by("__name__")
                .limit(page_size)
            )
            if cursor is not None:
                query = query.start_after(cursor)
            page = list(query.stream())
            for snapshot in page:
                if snapshot.id not in seen:
                    seen.add(snapshot.id)
                    yield snapshot
            if len(page) < page_size:
                break
            cursor = page[-1]


def process_pending_notifications(
    db,
    config: NotifierConfig,
    send: Callable[[NotifierConfig, EmailMessage], None] = send_email,
    now: Optional[datetime] = None,
) -> dict:
    """
    One pass over the outstanding notification requests.

    Returns counters (``sent``, ``failed``, ``retry``, ``closed``, ``waiting``)
    for logging and tests. Never raises for a single bad job.
    """
    counts = {"sent": 0, "failed": 0, "retry": 0, "closed": 0, "waiting": 0}
    for snapshot in _candidates(db):
        job_id = snapshot.id
        job_ref = db.collection("jobs").document(job_id)
        moment = now or datetime.now(timezone.utc)

        # Most candidates are simply waiting for their job. Decide that from
        # the snapshot already in hand and keep transactions for the requests
        # that need a write; _claim decides again on a fresh read.
        preview, _ = decide(snapshot.to_dict() or {}, moment)
        if preview == "wait":
            counts["waiting"] += 1
            continue
        if preview == "none":
            continue

        try:
            action, job = _claim(db.transaction(), job_ref, moment)
        except Exception as exc:  # noqa: BLE001 - one bad document must not stop the pass
            logger.warning("Notification claim failed for job %s: %s", job_id, exc)
            continue

        if action == "wait":
            counts["waiting"] += 1
            continue
        if action == "close":
            counts["closed"] += 1
            logger.info("Notification for job %s closed as %s", job_id, job.get("notifyState"))
            continue
        if action != "send":
            continue

        attempts = job.get("notifyAttempts", 1)
        try:
            message = build_message(config, job_id, job, job["notifyEmail"])
        except Exception as exc:  # noqa: BLE001
            # Not retryable: the job cannot be linked to (no share key).
            logger.error("Cannot build notification for job %s: %s", job_id, exc)
            _resolve(job_ref, STATE_FAILED, "unlinkable")
            counts["failed"] += 1
            continue

        try:
            send(config, message)
        except Exception as exc:  # noqa: BLE001 - SMTP raises many unrelated types
            # Log the exception class only: SMTP errors can echo the recipient.
            if attempts >= MAX_ATTEMPTS:
                logger.error(
                    "Notification for job %s failed after %d attempts (%s)",
                    job_id, attempts, type(exc).__name__,
                )
                _resolve(job_ref, STATE_FAILED, type(exc).__name__)
                counts["failed"] += 1
            else:
                logger.warning(
                    "Notification for job %s failed on attempt %d (%s); will retry",
                    job_id, attempts, type(exc).__name__,
                )
                _update(job_ref, {"notifyState": STATE_PENDING})
                counts["retry"] += 1
            continue

        _resolve(job_ref, STATE_SENT)
        counts["sent"] += 1
        logger.info("Notification sent for job %s", job_id)
    return counts


def _update(job_ref, fields: dict) -> None:
    try:
        job_ref.update(fields)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record notification state for job %s: %s", job_ref.id, exc)


def _resolve(job_ref, state: str, error: Optional[str] = None) -> None:
    fields = {
        "notifyState": state,
        "notifyEmail": firestore.DELETE_FIELD,
        "notifyResolvedAt": firestore.SERVER_TIMESTAMP,
    }
    if error:
        fields["notifyError"] = error[:100]
    _update(job_ref, fields)


def run_notifier(db, config: NotifierConfig, stop: Optional[threading.Event] = None) -> None:
    """Poll until ``stop`` is set. Meant to run in a daemon thread."""
    stop = stop or threading.Event()
    logger.info(
        "Email notifier running (every %.0fs, via %s:%d)",
        config.poll_seconds, config.smtp_host, config.smtp_port,
    )
    while not stop.is_set():
        try:
            counts = process_pending_notifications(db, config)
            if counts["sent"] or counts["failed"] or counts["retry"] or counts["closed"]:
                logger.info("Notifier pass: %s", counts)
        except Exception as exc:  # noqa: BLE001 - keep the thread alive
            logger.warning("Notifier pass failed: %s", exc)
        stop.wait(config.poll_seconds)


def start_notifier(db, environ=None) -> Optional[threading.Thread]:
    """
    Start the notifier thread if email is configured.

    Returns the thread, or None when email is off. A broken configuration is
    logged and leaves the notifier off; it never stops the worker from
    processing jobs.
    """
    try:
        config = load_config(environ)
    except ValueError as exc:
        logger.error("Email notifications disabled: %s", exc)
        return None
    if config is None:
        logger.info("Email notifications are off (SMTP_HOST / EMAIL_FROM not set).")
        return None
    thread = threading.Thread(
        target=run_notifier, args=(db, config), name="email-notifier", daemon=True
    )
    thread.start()
    return thread
