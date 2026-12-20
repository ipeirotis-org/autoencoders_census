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

Two ways to send, chosen by configuration (all read from the environment;
with none of it set the notifier stays off):

Postmark, over its HTTP API. This is what production uses:

    POSTMARK_SERVER_TOKEN  the Postmark server's API token (keep it in a
                           secret store)
    MAIL_FROM_ADDRESS      sender address: on a domain verified in Postmark,
                           or a confirmed sender signature
    MAIL_FROM_NAME         display name, default "Aletheia"
    MAIL_STREAM            Postmark message stream, default "outbound"

SMTP, for any other mail service and for local testing:

    SMTP_HOST              SMTP server host
    SMTP_PORT              default 587
    SMTP_SECURITY          "starttls" (default), "ssl" or "none"
    SMTP_USERNAME          optional
    SMTP_PASSWORD          optional
    EMAIL_FROM             whole From header, e.g. "Aletheia <noreply@example.org>"
                           (MAIL_FROM_ADDRESS and MAIL_FROM_NAME work here too
                           and take precedence)

Both:

    APP_BASE_URL           public URL of the web app, e.g. https://example.org
    NOTIFY_POLL_SECONDS    default 30
    MAIL_PROVIDER          "postmark" or "smtp". Unset: Postmark when
                           POSTMARK_SERVER_TOKEN is set, else SMTP when
                           SMTP_HOST is set.

Messages sent through Postmark have open and link tracking switched off: the
link carries the job's share key, and click tracking would rewrite it to pass
through a redirect.
"""

from __future__ import annotations

import logging
import os
import re
import smtplib
import ssl
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid, parseaddr
from typing import Callable, Optional
from urllib.parse import quote

import requests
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
# before trying again, so a brief mail outage does not burn every attempt.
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

PROVIDER_SMTP = "smtp"
PROVIDER_POSTMARK = "postmark"
POSTMARK_API_URL = "https://api.postmarkapp.com/email"
POSTMARK_TIMEOUT_SECONDS = 20
POSTMARK_DEFAULT_STREAM = "outbound"
# Groups these messages in Postmark's activity view. Fixed, like the text.
POSTMARK_TAG = "analysis-ready"
# Postmark ErrorCodes that another attempt cannot fix. 406: the address is
# inactive (it bounced before, or its owner reported a message as spam).
POSTMARK_PERMANENT_CODES = frozenset({406})
DEFAULT_FROM_NAME = "Aletheia"

# Deliberately strict: one address, no display name, no whitespace or
# control characters (which also rules out header injection).
_EMAIL_RE = re.compile(r"^[^\s@<>\",;:\\]+@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\.[A-Za-z]{2,}$")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SHARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_STREAM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class NotifierConfig:
    email_from: str
    app_base_url: str
    provider: str = PROVIDER_SMTP
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_security: str = "starttls"
    smtp_username: Optional[str] = None
    # Secrets stay out of repr(), so a logged config never shows them.
    smtp_password: Optional[str] = field(default=None, repr=False)
    postmark_token: Optional[str] = field(default=None, repr=False)
    postmark_stream: str = POSTMARK_DEFAULT_STREAM
    poll_seconds: float = DEFAULT_POLL_SECONDS

    @property
    def transport(self) -> str:
        """Where messages go, for log lines. Never includes a secret."""
        if self.provider == PROVIDER_POSTMARK:
            return f"Postmark, stream {self.postmark_stream}"
        return f"{self.smtp_host}:{self.smtp_port}"


class PostmarkError(Exception):
    """Postmark did not accept the message.

    Carries the HTTP status and Postmark's numeric ErrorCode only. The
    provider's message text is left out on purpose: it can echo the
    recipient's address, and this exception's text is logged and stored on
    the job document.
    """

    def __init__(self, status: int, code: Optional[int] = None):
        self.status = status
        self.code = code
        detail = f"HTTP {status}"
        if code is not None:
            detail += f", Postmark error {code}"
        super().__init__(detail)

    @property
    def permanent(self) -> bool:
        return self.code in POSTMARK_PERMANENT_CODES


def _sender(env) -> str:
    """
    The From header. MAIL_FROM_ADDRESS (with MAIL_FROM_NAME) when set,
    otherwise EMAIL_FROM as given.
    """
    address = (env.get("MAIL_FROM_ADDRESS") or "").strip()
    if not address:
        return (env.get("EMAIL_FROM") or "").strip()
    if not is_valid_recipient(address):
        raise ValueError("MAIL_FROM_ADDRESS must be one bare email address")
    name = (env.get("MAIL_FROM_NAME") or DEFAULT_FROM_NAME).strip()
    if "\n" in name or "\r" in name:
        raise ValueError("MAIL_FROM_NAME must be a single line")
    return formataddr((name, address))


def load_config(environ=None) -> Optional[NotifierConfig]:
    """
    Build the notifier configuration from the environment.

    Returns None when email is not configured, which is the normal state for
    local development. Raises ValueError when it is configured but invalid,
    so a typo fails loudly at startup instead of silently dropping emails.
    """
    env = os.environ if environ is None else environ
    provider = (env.get("MAIL_PROVIDER") or "").strip().lower()
    if provider not in ("", PROVIDER_POSTMARK, PROVIDER_SMTP):
        raise ValueError("MAIL_PROVIDER must be postmark or smtp")
    token = (env.get("POSTMARK_SERVER_TOKEN") or "").strip()
    host = (env.get("SMTP_HOST") or "").strip()
    sender = _sender(env)
    base_url = (env.get("APP_BASE_URL") or "").strip().rstrip("/")

    if not provider:
        provider = PROVIDER_POSTMARK if token else PROVIDER_SMTP if host else ""
    if not provider:
        if not sender:
            return None
        raise ValueError(
            "Email notifications are partly configured; missing POSTMARK_SERVER_TOKEN or SMTP_HOST"
        )

    if provider == PROVIDER_POSTMARK:
        required = (("POSTMARK_SERVER_TOKEN", token), ("MAIL_FROM_ADDRESS", sender))
    else:
        required = (("SMTP_HOST", host), ("EMAIL_FROM", sender))
    missing = [name for name, value in (*required, ("APP_BASE_URL", base_url)) if not value]
    if missing:
        raise ValueError(
            "Email notifications are partly configured; missing " + ", ".join(missing)
        )
    if not re.match(r"^https?://[^\s/]+", base_url):
        raise ValueError("APP_BASE_URL must be an http(s) URL")
    if "\n" in sender or "\r" in sender:
        raise ValueError("EMAIL_FROM must be a single line")

    try:
        poll = float(env.get("NOTIFY_POLL_SECONDS") or DEFAULT_POLL_SECONDS)
    except ValueError as exc:
        raise ValueError("NOTIFY_POLL_SECONDS must be a number") from exc
    poll = max(5.0, poll)

    if provider == PROVIDER_POSTMARK:
        stream = (env.get("MAIL_STREAM") or POSTMARK_DEFAULT_STREAM).strip()
        if not _STREAM_RE.match(stream):
            raise ValueError("MAIL_STREAM must be a Postmark message stream id")
        return NotifierConfig(
            provider=PROVIDER_POSTMARK,
            postmark_token=token,
            postmark_stream=stream,
            email_from=sender,
            app_base_url=base_url,
            poll_seconds=poll,
        )

    security = (env.get("SMTP_SECURITY") or "starttls").strip().lower()
    if security not in ("starttls", "ssl", "none"):
        raise ValueError("SMTP_SECURITY must be starttls, ssl or none")
    try:
        port = int(env.get("SMTP_PORT") or (465 if security == "ssl" else 587))
    except ValueError as exc:
        raise ValueError("SMTP_PORT must be a number") from exc

    return NotifierConfig(
        provider=PROVIDER_SMTP,
        smtp_host=host,
        smtp_port=port,
        smtp_security=security,
        smtp_username=(env.get("SMTP_USERNAME") or "").strip() or None,
        smtp_password=env.get("SMTP_PASSWORD") or None,
        email_from=sender,
        app_base_url=base_url,
        poll_seconds=poll,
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


def postmark_payload(config: NotifierConfig, message: EmailMessage) -> dict:
    """The message as a Postmark API request body."""
    plain = message.get_body(preferencelist=("plain",))
    html = message.get_body(preferencelist=("html",))
    payload = {
        "From": str(message["From"]),
        "To": str(message["To"]),
        "Subject": str(message["Subject"]),
        "TextBody": plain.get_content() if plain is not None else "",
        "MessageStream": config.postmark_stream,
        # Off on purpose: see the module docstring.
        "TrackOpens": False,
        "TrackLinks": "None",
        "Tag": POSTMARK_TAG,
        "Headers": [{"Name": "Auto-Submitted", "Value": "auto-generated"}],
    }
    if html is not None:
        payload["HtmlBody"] = html.get_content()
    return payload


def send_postmark(config: NotifierConfig, message: EmailMessage) -> None:
    """
    Deliver one message through Postmark's API. Raises on any failure:
    a network error from ``requests``, or :class:`PostmarkError` for any
    answer other than an accepted message.
    """
    response = requests.post(
        POSTMARK_API_URL,
        json=postmark_payload(config, message),
        headers={
            "Accept": "application/json",
            "X-Postmark-Server-Token": config.postmark_token or "",
        },
        timeout=POSTMARK_TIMEOUT_SECONDS,
    )
    code = None
    try:
        body = response.json()
    except ValueError:
        # Not JSON: the answer came from something in front of the API.
        body = None
    if isinstance(body, dict) and isinstance(body.get("ErrorCode"), int):
        code = body["ErrorCode"]
    if response.status_code != 200 or code != 0:
        raise PostmarkError(response.status_code, code)


def deliver(config: NotifierConfig, message: EmailMessage) -> None:
    """Send through the configured provider. Raises on any failure."""
    if config.provider == PROVIDER_POSTMARK:
        send_postmark(config, message)
    else:
        send_email(config, message)


def _failure_reason(exc: Exception) -> str:
    """
    What to log and store for a failed send. Only text known to be free of
    the recipient's address: mail errors can echo it.
    """
    if isinstance(exc, PostmarkError):
        return f"PostmarkError ({exc})"
    return type(exc).__name__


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
    send: Callable[[NotifierConfig, EmailMessage], None] = deliver,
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
        except Exception as exc:  # noqa: BLE001 - mail libraries raise many unrelated types
            reason = _failure_reason(exc)
            if getattr(exc, "permanent", False):
                # The provider will not take this address: trying again
                # only keeps the address on record longer.
                logger.error("Notification for job %s cannot be delivered (%s)", job_id, reason)
                _resolve(job_ref, STATE_FAILED, reason)
                counts["failed"] += 1
            elif attempts >= MAX_ATTEMPTS:
                logger.error(
                    "Notification for job %s failed after %d attempts (%s)",
                    job_id, attempts, reason,
                )
                _resolve(job_ref, STATE_FAILED, reason)
                counts["failed"] += 1
            else:
                logger.warning(
                    "Notification for job %s failed on attempt %d (%s); will retry",
                    job_id, attempts, reason,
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
    logger.info("Email notifier running (every %.0fs, via %s)", config.poll_seconds, config.transport)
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
        logger.info("Email notifications are off (no mail settings; see notifications.py).")
        return None
    thread = threading.Thread(
        target=run_notifier, args=(db, config), name="email-notifier", daemon=True
    )
    thread.start()
    return thread
