"""
Tests for the "email me when it's ready" notifier (notifications.py).

Firestore is replaced by a small in-memory fake: a dict of job documents with
just enough of the client surface (collection/where/limit/stream, document,
transaction) for the notifier to run. conftest.py turns
``firestore.transactional`` into a pass-through, so ``_claim`` runs as a plain
function against the fake transaction.
"""

from datetime import datetime, timedelta, timezone

import pytest
from google.cloud import firestore

import notifications
from notifications import (
    MAX_ATTEMPTS,
    NotifierConfig,
    build_message,
    decide,
    is_valid_recipient,
    load_config,
    process_pending_notifications,
    results_url,
    start_notifier,
)

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
SHARE_KEY = "abcDEF123_-abcDEF123_-abcDEF1234"

CONFIG = NotifierConfig(
    smtp_host="smtp.example.org",
    smtp_port=587,
    smtp_security="starttls",
    smtp_username=None,
    smtp_password=None,
    email_from="Aletheia <noreply@example.org>",
    app_base_url="https://app.example.org",
)


# --------------------------------------------------------------------------
# In-memory Firestore fake
# --------------------------------------------------------------------------


def _apply(doc: dict, fields: dict) -> None:
    for key, value in fields.items():
        if value is firestore.DELETE_FIELD:
            doc.pop(key, None)
        elif value is firestore.SERVER_TIMESTAMP:
            doc[key] = NOW
        else:
            doc[key] = value


class FakeSnapshot:
    def __init__(self, doc_id, data):
        self.id = doc_id
        self._data = None if data is None else dict(data)
        self.exists = data is not None

    def to_dict(self):
        return None if self._data is None else dict(self._data)


class FakeDocRef:
    def __init__(self, store, doc_id):
        self._store = store
        self.id = doc_id

    def get(self, transaction=None):
        return FakeSnapshot(self.id, self._store.get(self.id))

    def update(self, fields):
        _apply(self._store[self.id], fields)


class FakeQuery:
    """
    The slice of the Firestore query API the notifier uses, with the real
    semantics that matter here: results come back ordered by document id,
    `limit` truncates, `start_after` resumes past a cursor document, and
    `select` returns only the named fields.
    """

    def __init__(self, db, field=None, value=None, fields=None, limit=None, after=None):
        self._db = db
        self._store = db.jobs
        self._field, self._value = field, value
        self._fields, self._limit, self._after = fields, limit, after

    def _copy(self, **changes):
        state = {
            "field": self._field, "value": self._value, "fields": self._fields,
            "limit": self._limit, "after": self._after,
        }
        state.update(changes)
        return FakeQuery(self._db, **state)

    def where(self, filter=None):  # noqa: A002 - mirrors the Firestore API
        # FieldFilter keeps its arguments as field_path / op_string / value.
        assert filter.op_string == "=="
        return self._copy(field=filter.field_path, value=filter.value)

    def select(self, field_paths):
        return self._copy(fields=tuple(field_paths))

    def order_by(self, field_path):
        assert field_path == "__name__"
        return self

    def limit(self, n):
        return self._copy(limit=n)

    def start_after(self, snapshot):
        return self._copy(after=snapshot.id)

    def stream(self):
        self._db.pages_read += 1
        ids = sorted(
            doc_id for doc_id, data in self._store.items()
            if data.get(self._field) == self._value
        )
        if self._after is not None:
            ids = [doc_id for doc_id in ids if doc_id > self._after]
        if self._limit is not None:
            ids = ids[: self._limit]
        snapshots = []
        for doc_id in ids:
            data = self._store[doc_id]
            if self._fields is not None:
                data = {key: data[key] for key in self._fields if key in data}
            snapshots.append(FakeSnapshot(doc_id, data))
        return snapshots

    def document(self, doc_id):
        return FakeDocRef(self._store, doc_id)


class FakeTransaction:
    def update(self, ref, fields):
        ref.update(fields)


class FakeDb:
    def __init__(self, jobs):
        self.jobs = jobs
        self.pages_read = 0
        self.transactions = 0

    def collection(self, name):
        assert name == "jobs"
        return FakeQuery(self)

    def transaction(self):
        self.transactions += 1
        return FakeTransaction()


def make_job(**overrides):
    job = {
        "status": "complete",
        "userId": "guest-1",
        "shareToken": SHARE_KEY,
        "createdAt": NOW - timedelta(minutes=10),
        "notifyEmail": "person@example.com",
        "notifyState": "pending",
        "notifyRequestedAt": NOW - timedelta(minutes=5),
    }
    job.update(overrides)
    return job


class Outbox:
    """Stands in for send_email and records what would have gone out."""

    def __init__(self, fail_times=0):
        self.messages = []
        self.fail_times = fail_times
        self.calls = 0

    def __call__(self, config, message):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("smtp down")
        self.messages.append(message)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


class TestLoadConfig:
    def test_off_when_nothing_is_set(self):
        assert load_config({}) is None

    def test_complete_configuration(self):
        config = load_config(
            {
                "SMTP_HOST": "smtp.example.org",
                "EMAIL_FROM": "Aletheia <noreply@example.org>",
                "APP_BASE_URL": "https://app.example.org/",
                "SMTP_USERNAME": "user",
                "SMTP_PASSWORD": "secret",
            }
        )
        assert config.smtp_port == 587
        assert config.smtp_security == "starttls"
        # Trailing slash is dropped so links never contain "//job".
        assert config.app_base_url == "https://app.example.org"
        assert config.smtp_username == "user"

    def test_ssl_defaults_to_port_465(self):
        config = load_config(
            {
                "SMTP_HOST": "smtp.example.org",
                "EMAIL_FROM": "a@example.org",
                "APP_BASE_URL": "https://app.example.org",
                "SMTP_SECURITY": "ssl",
            }
        )
        assert config.smtp_port == 465

    def test_partial_configuration_is_an_error(self):
        with pytest.raises(ValueError, match="APP_BASE_URL"):
            load_config({"SMTP_HOST": "smtp.example.org", "EMAIL_FROM": "a@example.org"})

    @pytest.mark.parametrize(
        "override",
        [
            {"APP_BASE_URL": "app.example.org"},
            {"SMTP_SECURITY": "plain"},
            {"SMTP_PORT": "smtp"},
            {"EMAIL_FROM": "a@example.org\nBcc: x@example.org"},
        ],
    )
    def test_invalid_values_are_rejected(self, override):
        env = {
            "SMTP_HOST": "smtp.example.org",
            "EMAIL_FROM": "a@example.org",
            "APP_BASE_URL": "https://app.example.org",
        }
        env.update(override)
        with pytest.raises(ValueError):
            load_config(env)

    def test_start_notifier_stays_off_without_configuration(self):
        assert start_notifier(FakeDb({}), environ={}) is None

    def test_start_notifier_survives_a_broken_configuration(self):
        # A typo must not stop the worker from processing jobs.
        assert start_notifier(FakeDb({}), environ={"SMTP_HOST": "smtp.example.org"}) is None


# --------------------------------------------------------------------------
# Message
# --------------------------------------------------------------------------


class TestMessage:
    @pytest.mark.parametrize(
        "address",
        ["person@example.com", "first.last+tag@sub.example.co.uk"],
    )
    def test_accepts_plain_addresses(self, address):
        assert is_valid_recipient(address)

    @pytest.mark.parametrize(
        "address",
        [
            None,
            "",
            "no-at-sign",
            "a@b",
            "Name <a@example.com>",
            "a@example.com, b@example.com",
            "a@example.com\nBcc: b@example.com",
            "a b@example.com",
            "x" * 250 + "@example.com",
        ],
    )
    def test_rejects_anything_else(self, address):
        assert not is_valid_recipient(address)

    def test_link_contains_job_and_share_key(self):
        url = results_url(CONFIG, "job-123", make_job())
        assert url == f"https://app.example.org/job/job-123?key={SHARE_KEY}"

    @pytest.mark.parametrize("token", [None, "", "short", "has space in it 1234567890", 12345])
    def test_no_link_without_a_usable_share_key(self, token):
        assert results_url(CONFIG, "job-123", make_job(shareToken=token)) is None

    def test_no_link_for_a_malformed_job_id(self):
        assert results_url(CONFIG, "job/../x", make_job()) is None

    def test_complete_message(self):
        message = build_message(CONFIG, "job-123", make_job(), "person@example.com")
        assert message["To"] == "person@example.com"
        assert message["From"] == "Aletheia <noreply@example.org>"
        assert message["Subject"] == "Your Aletheia analysis is ready"
        body = message.get_body(preferencelist=("plain",)).get_content()
        assert f"https://app.example.org/job/job-123?key={SHARE_KEY}" in body
        # createdAt is 2026-12-19, so the link is good for seven more days.
        assert "December 26, 2026" in body
        html = message.get_body(preferencelist=("html",)).get_content()
        assert f'href="https://app.example.org/job/job-123?key={SHARE_KEY}"' in html

    def test_error_message(self):
        message = build_message(CONFIG, "job-123", make_job(status="error"), "person@example.com")
        assert message["Subject"] == "Your Aletheia analysis could not be completed"

    def test_nothing_the_uploader_typed_reaches_the_message(self):
        job = make_job(
            status="error",
            fileName="BUY-CHEAP-PILLS.csv",
            error="visit http://spam.example now",
            outliers=[{"data": {"col": "http://spam.example"}}],
        )
        text = build_message(CONFIG, "job-123", job, "person@example.com").as_string()
        assert "BUY-CHEAP-PILLS" not in text
        assert "spam.example" not in text


# --------------------------------------------------------------------------
# Decision rules
# --------------------------------------------------------------------------


class TestDecide:
    def test_finished_job_is_claimed(self):
        action, updates = decide(make_job(), NOW)
        assert action == "send"
        assert updates == {"notifyState": "sending", "notifyClaimedAt": NOW, "notifyAttempts": 1}

    def test_failed_job_also_notifies(self):
        assert decide(make_job(status="error"), NOW)[0] == "send"

    @pytest.mark.parametrize("status", ["queued", "processing", "training", "scoring"])
    def test_running_job_waits(self, status):
        assert decide(make_job(status=status), NOW) == ("wait", None)

    def test_canceled_job_is_closed_without_sending(self):
        action, updates = decide(make_job(status="canceled"), NOW)
        assert action == "close"
        assert updates["notifyState"] == "skipped"
        assert updates["notifyEmail"] is firestore.DELETE_FIELD

    def test_job_that_never_finishes_expires(self):
        job = make_job(status="processing", notifyRequestedAt=NOW - timedelta(hours=25))
        action, updates = decide(job, NOW)
        assert action == "close"
        assert updates["notifyState"] == "expired"
        assert updates["notifyEmail"] is firestore.DELETE_FIELD

    @pytest.mark.parametrize("state", ["sent", "failed", "skipped", "expired", None])
    def test_resolved_requests_are_left_alone(self, state):
        assert decide(make_job(notifyState=state), NOW) == ("none", None)

    def test_fresh_claim_by_another_worker_is_respected(self):
        job = make_job(notifyState="sending", notifyClaimedAt=NOW - timedelta(minutes=1), notifyAttempts=1)
        assert decide(job, NOW) == ("none", None)

    def test_abandoned_claim_is_taken_over(self):
        job = make_job(notifyState="sending", notifyClaimedAt=NOW - timedelta(minutes=30), notifyAttempts=1)
        action, updates = decide(job, NOW)
        assert action == "send"
        assert updates["notifyAttempts"] == 2

    def test_retry_waits_for_the_backoff(self):
        job = make_job(notifyAttempts=1, notifyClaimedAt=NOW - timedelta(seconds=30))
        assert decide(job, NOW) == ("wait", None)
        job = make_job(notifyAttempts=1, notifyClaimedAt=NOW - timedelta(minutes=3))
        assert decide(job, NOW)[0] == "send"

    def test_gives_up_after_max_attempts(self):
        job = make_job(notifyAttempts=MAX_ATTEMPTS, notifyClaimedAt=NOW - timedelta(hours=1))
        action, updates = decide(job, NOW)
        assert action == "close"
        assert updates["notifyState"] == "failed"

    def test_bad_address_is_closed_not_sent(self):
        action, updates = decide(make_job(notifyEmail="a@example.com\nBcc: b@example.com"), NOW)
        assert action == "close"
        assert updates["notifyState"] == "failed"


# --------------------------------------------------------------------------
# End to end against the fake Firestore
# --------------------------------------------------------------------------


class TestProcessPendingNotifications:
    def test_sends_once_and_forgets_the_address(self):
        db = FakeDb({"job-1": make_job()})
        outbox = Outbox()

        counts = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert counts["sent"] == 1
        assert len(outbox.messages) == 1
        assert outbox.messages[0]["To"] == "person@example.com"
        job = db.jobs["job-1"]
        assert job["notifyState"] == "sent"
        assert "notifyEmail" not in job
        # Fields the notifier does not own are untouched.
        assert job["status"] == "complete"
        assert job["userId"] == "guest-1"
        assert job["shareToken"] == SHARE_KEY

        # A second pass finds nothing to do.
        again = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)
        assert again["sent"] == 0
        assert len(outbox.messages) == 1

    def test_running_jobs_are_left_pending(self):
        db = FakeDb({"job-1": make_job(status="processing")})
        outbox = Outbox()

        counts = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert counts["waiting"] == 1
        assert outbox.messages == []
        assert db.jobs["job-1"]["notifyState"] == "pending"
        assert db.jobs["job-1"]["notifyEmail"] == "person@example.com"

    def test_jobs_without_a_request_are_ignored(self):
        job = make_job()
        del job["notifyState"], job["notifyEmail"]
        db = FakeDb({"job-1": job})
        outbox = Outbox()

        process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert outbox.messages == []

    def test_canceled_job_is_closed_and_address_removed(self):
        db = FakeDb({"job-1": make_job(status="canceled")})
        outbox = Outbox()

        counts = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert counts["closed"] == 1
        assert outbox.messages == []
        assert db.jobs["job-1"]["notifyState"] == "skipped"
        assert "notifyEmail" not in db.jobs["job-1"]

    def test_smtp_failure_is_retried_then_delivered(self):
        db = FakeDb({"job-1": make_job()})
        outbox = Outbox(fail_times=1)

        first = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)
        assert first["retry"] == 1
        assert db.jobs["job-1"]["notifyState"] == "pending"
        assert db.jobs["job-1"]["notifyEmail"] == "person@example.com"

        # Too soon: the backoff holds the retry.
        soon = process_pending_notifications(db, CONFIG, send=outbox, now=NOW + timedelta(seconds=30))
        assert soon["waiting"] == 1
        assert outbox.calls == 1

        later = process_pending_notifications(db, CONFIG, send=outbox, now=NOW + timedelta(minutes=5))
        assert later["sent"] == 1
        assert db.jobs["job-1"]["notifyState"] == "sent"
        assert "notifyEmail" not in db.jobs["job-1"]

    def test_gives_up_after_repeated_failures(self):
        db = FakeDb({"job-1": make_job()})
        outbox = Outbox(fail_times=99)

        moment = NOW
        for _ in range(MAX_ATTEMPTS + 2):
            process_pending_notifications(db, CONFIG, send=outbox, now=moment)
            moment += timedelta(minutes=30)

        assert outbox.calls == MAX_ATTEMPTS
        job = db.jobs["job-1"]
        assert job["notifyState"] == "failed"
        assert job["notifyError"] == "ConnectionError"
        assert "notifyEmail" not in job

    def test_job_without_share_key_fails_without_sending(self):
        db = FakeDb({"job-1": make_job(shareToken=None)})
        outbox = Outbox()

        counts = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert counts["failed"] == 1
        assert outbox.calls == 0
        assert db.jobs["job-1"]["notifyState"] == "failed"
        assert "notifyEmail" not in db.jobs["job-1"]

    def test_one_bad_job_does_not_block_the_rest(self, monkeypatch):
        db = FakeDb({"bad": make_job(), "good": make_job(notifyEmail="other@example.com")})
        outbox = Outbox()
        real_claim = notifications._claim

        def flaky_claim(transaction, job_ref, now):
            if job_ref.id == "bad":
                raise RuntimeError("firestore unavailable")
            return real_claim(transaction, job_ref, now)

        monkeypatch.setattr(notifications, "_claim", flaky_claim)

        counts = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert counts["sent"] == 1
        assert [m["To"] for m in outbox.messages] == ["other@example.com"]
        assert db.jobs["bad"]["notifyState"] == "pending"

    def test_two_workers_do_not_both_send(self):
        # Worker A has claimed the job; worker B's pass must skip it.
        db = FakeDb(
            {
                "job-1": make_job(
                    notifyState="sending", notifyClaimedAt=NOW - timedelta(seconds=5), notifyAttempts=1
                )
            }
        )
        outbox = Outbox()

        process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert outbox.calls == 0


class TestCandidatePaging:
    """
    The scan must reach every outstanding request. Reading only a fixed-size
    window would return the same still-running jobs on every pass and never
    get to finished jobs sorted after them.
    """

    def test_ready_job_behind_many_waiting_jobs_is_sent(self):
        jobs = {
            f"a-{i:04d}": make_job(status="training", notifyEmail=f"w{i}@example.com")
            for i in range(notifications.PAGE_SIZE * 2 + 30)
        }
        jobs["z-ready"] = make_job(notifyEmail="ready@example.com")
        db = FakeDb(jobs)
        outbox = Outbox()

        counts = process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert [m["To"] for m in outbox.messages] == ["ready@example.com"]
        assert counts["sent"] == 1
        assert counts["waiting"] == notifications.PAGE_SIZE * 2 + 30
        assert db.jobs["z-ready"]["notifyState"] == "sent"

    def test_abandoned_claim_behind_fresh_claims_is_taken_over(self):
        fresh = {
            "notifyState": "sending",
            "notifyClaimedAt": NOW - timedelta(seconds=5),
            "notifyAttempts": 1,
        }
        jobs = {f"a-{i:04d}": make_job(**fresh) for i in range(notifications.PAGE_SIZE + 20)}
        jobs["z-abandoned"] = make_job(
            notifyState="sending",
            notifyClaimedAt=NOW - notifications.STALE_CLAIM - timedelta(minutes=1),
            notifyAttempts=1,
            notifyEmail="late@example.com",
        )
        db = FakeDb(jobs)
        outbox = Outbox()

        process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert [m["To"] for m in outbox.messages] == ["late@example.com"]

    def test_every_candidate_is_visited_exactly_once(self):
        jobs = {f"job-{i:02d}": make_job(status="training") for i in range(7)}
        jobs["other"] = make_job(notifyState="sent")
        db = FakeDb(jobs)

        seen = [snapshot.id for snapshot in notifications._candidates(db, page_size=3)]

        assert seen == [f"job-{i:02d}" for i in range(7)]

    def test_a_full_last_page_ends_the_scan(self):
        # Exactly one page of results: one more read finds nothing and stops.
        db = FakeDb({f"job-{i}": make_job(status="training") for i in range(3)})

        seen = list(notifications._candidates(db, page_size=3))

        assert len(seen) == 3
        # Two reads for "pending" (a full page, then an empty one), one for "sending".
        assert db.pages_read == 3

    def test_documents_resolved_mid_scan_do_not_shift_the_cursor(self):
        # Sending a message takes its job out of the "pending" result set
        # while the scan is still running; nothing may be skipped as a result.
        jobs = {f"job-{i:02d}": make_job(notifyEmail=f"p{i}@example.com") for i in range(7)}
        db = FakeDb(jobs)
        outbox = Outbox()

        process_pending_notifications(db, CONFIG, send=outbox, now=NOW)

        assert sorted(m["To"] for m in outbox.messages) == sorted(
            f"p{i}@example.com" for i in range(7)
        )

    def test_scan_reads_only_the_decision_fields(self):
        db = FakeDb({"job-1": make_job(outliers=[{"data": {"q1": "a"}}] * 100)})

        (snapshot,) = list(notifications._candidates(db))

        assert set(snapshot.to_dict()) <= set(notifications.DECISION_FIELDS)
        assert "outliers" not in snapshot.to_dict()
        assert "shareToken" not in snapshot.to_dict()

    def test_waiting_jobs_cost_no_transaction(self):
        db = FakeDb({f"job-{i}": make_job(status="training") for i in range(5)})

        counts = process_pending_notifications(db, CONFIG, send=Outbox(), now=NOW)

        assert counts["waiting"] == 5
        assert db.transactions == 0

    def test_decision_fields_cover_everything_decide_reads(self):
        # decide() previews a projected snapshot; a field it reads but the
        # projection omits would make the preview and the transaction disagree.
        class Recorder(dict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.read = set()

            def get(self, key, default=None):
                self.read.add(key)
                return super().get(key, default)

        variants = [
            make_job(),
            make_job(status="training"),
            make_job(status="canceled"),
            make_job(notifyAttempts=1, notifyClaimedAt=NOW - timedelta(hours=1)),
            make_job(notifyState="sending", notifyClaimedAt=NOW - timedelta(hours=1), notifyAttempts=1),
            make_job(status="training", notifyRequestedAt=None),
        ]
        read = set()
        for job in variants:
            recorder = Recorder(job)
            decide(recorder, NOW)
            read |= recorder.read

        assert read <= set(notifications.DECISION_FIELDS)


class TestSendEmail:
    def test_starttls_login_and_send(self, monkeypatch):
        events = []

        class FakeSMTP:
            def __init__(self, host, port, timeout=None):
                events.append(("connect", host, port))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                events.append(("quit",))

            def starttls(self, context=None):
                events.append(("starttls",))

            def login(self, user, password):
                events.append(("login", user))

            def send_message(self, message):
                events.append(("send", message["To"]))

        monkeypatch.setattr(notifications.smtplib, "SMTP", FakeSMTP)
        config = NotifierConfig(
            smtp_host="smtp.example.org",
            smtp_port=587,
            smtp_security="starttls",
            smtp_username="user",
            smtp_password="secret",
            email_from="a@example.org",
            app_base_url="https://app.example.org",
        )
        message = build_message(config, "job-1", make_job(), "person@example.com")

        notifications.send_email(config, message)

        assert events == [
            ("connect", "smtp.example.org", 587),
            ("starttls",),
            ("login", "user"),
            ("send", "person@example.com"),
            ("quit",),
        ]


# --------------------------------------------------------------------------
# Postmark
# --------------------------------------------------------------------------

POSTMARK_ENV = {
    "POSTMARK_SERVER_TOKEN": "server-token-123",
    "MAIL_FROM_ADDRESS": "no-reply@mail.example.org",
    "APP_BASE_URL": "https://app.example.org",
}

POSTMARK_CONFIG = NotifierConfig(
    provider="postmark",
    postmark_token="server-token-123",
    email_from="Aletheia <no-reply@mail.example.org>",
    app_base_url="https://app.example.org",
)


class TestPostmarkConfig:
    def test_a_server_token_selects_postmark(self):
        config = load_config(POSTMARK_ENV)

        assert config.provider == "postmark"
        assert config.postmark_token == "server-token-123"
        assert config.postmark_stream == "outbound"
        assert config.email_from == "Aletheia <no-reply@mail.example.org>"
        assert config.transport == "Postmark, stream outbound"

    def test_sender_name_and_stream_can_be_set(self):
        config = load_config(
            {**POSTMARK_ENV, "MAIL_FROM_NAME": "Aletheia at Example", "MAIL_STREAM": "notices"}
        )

        assert config.email_from == "Aletheia at Example <no-reply@mail.example.org>"
        assert config.postmark_stream == "notices"

    def test_a_token_read_from_a_secret_file_loses_its_newline(self):
        config = load_config({**POSTMARK_ENV, "POSTMARK_SERVER_TOKEN": "server-token-123\n"})

        assert config.postmark_token == "server-token-123"

    def test_email_from_is_accepted_as_the_postmark_sender(self):
        env = {k: v for k, v in POSTMARK_ENV.items() if k != "MAIL_FROM_ADDRESS"}
        config = load_config({**env, "EMAIL_FROM": "Aletheia <a@example.org>"})

        assert config.provider == "postmark"
        assert config.email_from == "Aletheia <a@example.org>"

    def test_mail_from_address_also_serves_smtp_and_wins_over_email_from(self):
        config = load_config(
            {
                "SMTP_HOST": "smtp.example.org",
                "EMAIL_FROM": "Old <old@example.org>",
                "MAIL_FROM_ADDRESS": "new@example.org",
                "APP_BASE_URL": "https://app.example.org",
            }
        )

        assert config.provider == "smtp"
        assert config.email_from == "Aletheia <new@example.org>"

    def test_mail_provider_overrides_the_automatic_choice(self):
        config = load_config(
            {
                **POSTMARK_ENV,
                "MAIL_PROVIDER": "smtp",
                "SMTP_HOST": "smtp.example.org",
            }
        )

        assert config.provider == "smtp"
        assert config.smtp_host == "smtp.example.org"
        assert config.postmark_token is None

    def test_smtp_settings_are_not_read_for_postmark(self):
        # A leftover SMTP value must not break a Postmark configuration.
        config = load_config({**POSTMARK_ENV, "SMTP_PORT": "not-a-number", "SMTP_SECURITY": "plain"})

        assert config.provider == "postmark"

    @pytest.mark.parametrize(
        "env, missing",
        [
            ({"MAIL_PROVIDER": "postmark", "MAIL_FROM_ADDRESS": "a@example.org",
              "APP_BASE_URL": "https://app.example.org"}, "POSTMARK_SERVER_TOKEN"),
            ({"POSTMARK_SERVER_TOKEN": "t", "APP_BASE_URL": "https://app.example.org"},
             "MAIL_FROM_ADDRESS"),
            ({"POSTMARK_SERVER_TOKEN": "t", "MAIL_FROM_ADDRESS": "a@example.org"}, "APP_BASE_URL"),
            # A sender with nothing to send through.
            ({"MAIL_FROM_ADDRESS": "a@example.org", "APP_BASE_URL": "https://app.example.org"},
             "POSTMARK_SERVER_TOKEN or SMTP_HOST"),
        ],
    )
    def test_partial_configuration_names_what_is_missing(self, env, missing):
        with pytest.raises(ValueError, match=missing):
            load_config(env)

    @pytest.mark.parametrize(
        "override",
        [
            {"MAIL_PROVIDER": "sendgrid"},
            {"MAIL_FROM_ADDRESS": "Aletheia <a@example.org>"},
            {"MAIL_FROM_ADDRESS": "a@example.org\nBcc: x@example.org"},
            {"MAIL_FROM_NAME": "Aletheia\nBcc: x@example.org"},
            {"MAIL_STREAM": "two words"},
            {"NOTIFY_POLL_SECONDS": "soon"},
        ],
    )
    def test_invalid_values_are_rejected(self, override):
        with pytest.raises(ValueError):
            load_config({**POSTMARK_ENV, **override})

    def test_secrets_never_appear_in_the_config_repr(self):
        postmark = load_config(POSTMARK_ENV)
        smtp = load_config(
            {
                "SMTP_HOST": "smtp.example.org",
                "SMTP_PASSWORD": "smtp-secret-456",
                "EMAIL_FROM": "a@example.org",
                "APP_BASE_URL": "https://app.example.org",
            }
        )

        assert "server-token-123" not in repr(postmark)
        assert "smtp-secret-456" not in repr(smtp)


class FakeResponse:
    def __init__(self, status_code=200, body=None, text=None):
        self.status_code = status_code
        self._body = body
        self._text = text

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


ACCEPTED = {"ErrorCode": 0, "Message": "OK", "MessageID": "id-1", "To": "person@example.com"}


class TestSendPostmark:
    def _post(self, monkeypatch, response):
        calls = []

        def fake_post(url, **kwargs):
            calls.append((url, kwargs))
            return response

        monkeypatch.setattr(notifications.requests, "post", fake_post)
        return calls

    def test_request_carries_the_message_with_tracking_off(self, monkeypatch):
        calls = self._post(monkeypatch, FakeResponse(200, ACCEPTED))
        message = build_message(POSTMARK_CONFIG, "job-1", make_job(), "person@example.com")

        notifications.send_postmark(POSTMARK_CONFIG, message)

        [(url, kwargs)] = calls
        assert url == "https://api.postmarkapp.com/email"
        assert kwargs["headers"]["X-Postmark-Server-Token"] == "server-token-123"
        assert kwargs["timeout"] == notifications.POSTMARK_TIMEOUT_SECONDS
        payload = kwargs["json"]
        assert payload["From"] == "Aletheia <no-reply@mail.example.org>"
        assert payload["To"] == "person@example.com"
        assert payload["Subject"] == "Your Aletheia analysis is ready"
        assert payload["MessageStream"] == "outbound"
        assert payload["TrackOpens"] is False
        assert payload["TrackLinks"] == "None"
        assert payload["Headers"] == [{"Name": "Auto-Submitted", "Value": "auto-generated"}]
        link = f"https://app.example.org/job/job-1?key={SHARE_KEY}"
        assert link in payload["TextBody"]
        assert f'href="{link}"' in payload["HtmlBody"]

    def test_the_configured_stream_is_used(self, monkeypatch):
        calls = self._post(monkeypatch, FakeResponse(200, ACCEPTED))
        config = load_config({**POSTMARK_ENV, "MAIL_STREAM": "notices"})

        notifications.send_postmark(config, build_message(config, "job-1", make_job(), "p@example.com"))

        assert calls[0][1]["json"]["MessageStream"] == "notices"

    @pytest.mark.parametrize(
        "response, status, code, permanent",
        [
            # Wrong or missing token.
            (FakeResponse(401, {"ErrorCode": 10, "Message": "bad token"}), 401, 10, False),
            # Inactive recipient: Postmark will never take this address.
            (FakeResponse(422, {"ErrorCode": 406, "Message": "inactive: person@example.com"}), 422, 406, True),
            # Refused before reaching the API (no JSON body).
            (FakeResponse(403, None), 403, None, False),
            (FakeResponse(503, None), 503, None, False),
            # A 200 that does not say the message was accepted.
            (FakeResponse(200, {"ErrorCode": 300, "Message": "invalid"}), 200, 300, False),
            (FakeResponse(200, None), 200, None, False),
        ],
    )
    def test_anything_but_an_accepted_message_raises(self, monkeypatch, response, status, code, permanent):
        self._post(monkeypatch, response)
        message = build_message(POSTMARK_CONFIG, "job-1", make_job(), "person@example.com")

        with pytest.raises(notifications.PostmarkError) as caught:
            notifications.send_postmark(POSTMARK_CONFIG, message)

        assert (caught.value.status, caught.value.code, caught.value.permanent) == (status, code, permanent)
        # The provider's text can name the recipient; ours must not.
        assert "person@example.com" not in str(caught.value)
        assert "person@example.com" not in notifications._failure_reason(caught.value)

    def test_deliver_uses_postmark_or_smtp_by_configuration(self, monkeypatch):
        calls = self._post(monkeypatch, FakeResponse(200, ACCEPTED))
        smtp_sent = []
        monkeypatch.setattr(notifications, "send_email", lambda config, message: smtp_sent.append(message))

        notifications.deliver(
            POSTMARK_CONFIG, build_message(POSTMARK_CONFIG, "job-1", make_job(), "p@example.com")
        )
        notifications.deliver(CONFIG, build_message(CONFIG, "job-1", make_job(), "p@example.com"))

        assert len(calls) == 1
        assert len(smtp_sent) == 1


class TestPostmarkFailures:
    def test_an_inactive_address_is_closed_at_once(self):
        db = FakeDb({"job-1": make_job()})
        calls = []

        def refuse(config, message):
            calls.append(message)
            raise notifications.PostmarkError(422, 406)

        counts = process_pending_notifications(db, POSTMARK_CONFIG, send=refuse, now=NOW)

        assert counts["failed"] == 1
        assert counts["retry"] == 0
        assert len(calls) == 1
        job = db.jobs["job-1"]
        assert job["notifyState"] == "failed"
        assert job["notifyError"] == "PostmarkError (HTTP 422, Postmark error 406)"
        assert "notifyEmail" not in job

    def test_a_refused_request_is_retried_and_then_delivered(self):
        db = FakeDb({"job-1": make_job()})
        sent = []

        def refuse_once(config, message):
            if not sent:
                sent.append(None)
                raise notifications.PostmarkError(403)
            sent.append(message)

        first = process_pending_notifications(db, POSTMARK_CONFIG, send=refuse_once, now=NOW)
        assert first["retry"] == 1
        assert db.jobs["job-1"]["notifyState"] == "pending"
        assert db.jobs["job-1"]["notifyEmail"] == "person@example.com"

        later = process_pending_notifications(
            db, POSTMARK_CONFIG, send=refuse_once, now=NOW + timedelta(minutes=5)
        )
        assert later["sent"] == 1
        assert db.jobs["job-1"]["notifyState"] == "sent"
        assert "notifyEmail" not in db.jobs["job-1"]

    def test_the_default_sender_follows_the_configuration(self, monkeypatch):
        posted = []

        def fake_post(url, **kwargs):
            posted.append(kwargs["json"]["To"])
            return FakeResponse(200, ACCEPTED)

        monkeypatch.setattr(notifications.requests, "post", fake_post)
        db = FakeDb({"job-1": make_job()})

        counts = process_pending_notifications(db, POSTMARK_CONFIG, now=NOW)

        assert counts["sent"] == 1
        assert posted == ["person@example.com"]
