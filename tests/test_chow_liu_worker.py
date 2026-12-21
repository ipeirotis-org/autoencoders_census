"""End-to-end tests for Chow-Liu web worker & Vertex task integration.

Verifies:
1. `worker.process_upload_local(..., model_type="chow_liu")` runs cleanly
   without importing TensorFlow, walks the full state machine
   (queued -> processing -> training -> scoring -> complete), ranks injected
   inattentive respondents near the top, persists `modelType == "chow_liu"`,
   and populates sorted per-column contribution percentages capped at 10.
2. `worker.process_upload_local(..., model_type="chow_liu")` honors
   cooperative cancellation before fitting.
3. `worker.callback()` forwards `modelType` from Pub/Sub messages to both
   local and Vertex handlers.
4. `train.task.train_and_predict(..., model_type="chow_liu")` runs without
   TensorFlow, writes structured outlier records with per-column
   contributions and "Original -> Predicted" diffs, and `train/task.py`'s
   CLI parser accepts `--model-type`.
"""

from __future__ import annotations

import inspect
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd


def _make_survey_csv_bytes(n_clean: int = 120, n_outliers: int = 10, seed: int = 7) -> bytes:
    """Build a synthetic correlated survey CSV with injected random outliers."""
    rng = np.random.RandomState(seed)
    q1 = rng.choice(["a", "b"], size=n_clean, p=[0.6, 0.4])
    q2 = np.where(q1 == "a", "x", "y")
    q3 = np.where(q1 == "a", "low", "high")
    q4 = np.where(q1 == "a", "yes", "no")
    clean = pd.DataFrame({
        "row_id": [f"clean_{i}" for i in range(n_clean)],
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "q4": q4,
    })
    # Break every pairwise dependency in the injected outlier rows
    outliers = pd.DataFrame({
        "row_id": [f"outlier_{i}" for i in range(n_outliers)],
        "q1": ["a"] * n_outliers,
        "q2": ["y"] * n_outliers,
        "q3": ["high"] * n_outliers,
        "q4": ["no"] * n_outliers,
    })
    df = pd.concat([clean, outliers], ignore_index=True)
    return df.to_csv(index=False).encode("utf-8")


def _make_mock_firestore_harness(job_id: str = "chow-liu-job"):
    """Create a stateful Firestore transaction + document harness."""
    state: dict = {"status": "queued"}
    transitions: list[str] = []

    class _FakeJobRef:
        id = job_id

        def get(self, transaction=None):
            snap = Mock()
            snap.exists = True
            snap.get = Mock(side_effect=lambda key, default=None: state.get(key, default))
            return snap

        def update(self, payload):
            state.update(payload)

    job_ref = _FakeJobRef()

    def make_transaction():
        txn = MagicMock()
        txn._read_only = False
        txn._id = b"test-txn"
        txn._max_attempts = 5
        txn.in_progress = True
        txn._write_pbs = []
        txn._clean_up = Mock()

        def _update(ref, payload):
            new_status = payload.get("status")
            if new_status is not None:
                val = new_status.value if hasattr(new_status, "value") else new_status
                transitions.append(val)
                state["status"] = val
            for k, v in payload.items():
                if k != "status":
                    state[k] = v

        txn.update.side_effect = _update
        return txn

    mock_db = MagicMock()
    mock_db.collection.return_value.document.return_value = job_ref
    mock_db.transaction.side_effect = make_transaction
    return mock_db, job_ref, state, transitions


def _make_mock_storage(csv_bytes: bytes):
    mock_blob = MagicMock()
    mock_blob.download_as_bytes.return_value = csv_bytes
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    mock_storage_client = MagicMock()
    mock_storage_client.bucket.return_value = mock_bucket
    return mock_storage_client


class TestChowLiuLocalWorker:
    def test_process_upload_local_chow_liu_runs_without_tensorflow(self):
        import worker

        csv_bytes = _make_survey_csv_bytes()
        mock_db, _job_ref, state, transitions = _make_mock_firestore_harness("cl-job-1")
        mock_storage = _make_mock_storage(csv_bytes)

        # Poison sys.modules["tensorflow"] = None so any TF import raises ImportError.
        with patch.dict(sys.modules, {"tensorflow": None}):
            with patch.object(worker, "db", mock_db), \
                 patch.object(worker.storage, "Client", return_value=mock_storage), \
                 patch.object(worker, "is_job_canceled", return_value=False):
                msg = MagicMock()
                msg.message_id = "msg-cl-1"
                worker.process_upload_local(
                    "cl-job-1",
                    "test-bucket",
                    "uploads/u1/survey.csv",
                    msg,
                    model_type="chow_liu",
                )

        assert transitions == ["processing", "training", "scoring", "complete"]
        assert state["status"] == "complete"
        assert state["modelType"] == "chow_liu"
        assert "modelPreset" not in state

        outliers = state["outliers"]
        assert len(outliers) == 100
        # Scores must be sorted descending and finite positive numbers
        scores = [o["reconstruction_error"] for o in outliers]
        assert scores == sorted(scores, reverse=True)
        assert scores[0] > scores[-1]

        # All 10 injected broken-correlation rows must land in the top 15
        top_ids = {o["data"]["row_id"] for o in outliers[:15]}
        assert all(f"outlier_{i}" in top_ids for i in range(10))

        # Each record carries its 1-based row in the uploaded file: the 120
        # clean rows come first, then the 10 injected ones.
        for rec in outliers:
            kind, number = rec["data"]["row_id"].split("_")
            expected = int(number) + 1 + (120 if kind == "outlier" else 0)
            assert rec["row"] == expected

        # Per-column contributions exist, are sorted descending, and sum to ~100%
        for rec in outliers[:10]:
            contribs = rec["contributions"]
            assert 1 <= len(contribs) <= 10
            pcts = [c["percentage"] for c in contribs]
            assert pcts == sorted(pcts, reverse=True)
            assert abs(sum(pcts) - 100.0) < 1e-4

        # Each contribution says what the row answered and what the tree
        # expected from the row's other answers. The injected rows answer
        # q1="a" with the "b" pattern everywhere else, so at least one
        # expected value differs from the answer.
        for rec in outliers[:10]:
            for contrib in rec["contributions"]:
                assert contrib["actual"] == rec["data"][contrib["column"]]
                assert isinstance(contrib["predicted"], str) and contrib["predicted"]
            assert any(c["actual"] != c["predicted"] for c in rec["contributions"])

        # The distribution of every row's score, with the lowest listed score
        # as the threshold.
        histogram = state["errorHistogram"]
        assert histogram["totalRows"] == 130
        assert sum(histogram["counts"]) == 130
        assert len(histogram["binEdges"]) == len(histogram["counts"]) + 1
        assert histogram["outlierThreshold"] == scores[-1]

        # The full export: one line per uploaded row, most anomalous first,
        # with the id column the model dropped and the expected answers.
        assert state["resultsCsvPath"] == "results/cl-job-1.csv"
        bucket = mock_storage.bucket.return_value
        assert any(call.args == ("results/cl-job-1.csv",) for call in bucket.blob.call_args_list)
        upload = bucket.blob.return_value.upload_from_string
        assert upload.call_args.kwargs["content_type"] == "text/csv"
        export = pd.read_csv(io.StringIO(upload.call_args.args[0]))
        assert list(export.columns) == [
            "row", "row_id",
            "q1", "q1 (predicted)", "q2", "q2 (predicted)",
            "q3", "q3 (predicted)", "q4", "q4 (predicted)",
            "straightlined", "auto_rpr", "reconstruction_error",
        ]
        assert len(export) == 130
        assert export["reconstruction_error"].is_monotonic_decreasing
        assert sorted(export["row"]) == list(range(1, 131))
        first = export.iloc[0]
        assert first["row_id"] == outliers[0]["data"]["row_id"]
        assert first["row"] == outliers[0]["row"]

    def test_time_only_for_review_and_kept_in_full_export(self):
        import worker

        raw = pd.read_csv(io.BytesIO(_make_survey_csv_bytes()))
        raw["Time (s)"] = [10, 20] * 65
        mock_db, _, state, _ = _make_mock_firestore_harness("timed")
        storage = _make_mock_storage(raw.to_csv(index=False).encode())
        with patch.object(worker, "db", mock_db), patch.object(
            worker.storage, "Client", return_value=storage
        ), patch.object(worker, "is_job_canceled", return_value=False):
            worker.process_upload_local(
                "timed", "test-bucket", "uploads/u1/survey.csv", MagicMock(),
                model_type="chow_liu", response_time_column="Time (s)",
            )
        assert state["status"] == "complete"
        assert state["surveySignals"]["timing"]["median_seconds"] == 15
        assert state["surveySignals"]["dependency"]["columns_used"] == 4
        assert [d["name"] for d in state["stats"]["ignored_columns"]] == ["row_id", "Time (s)"]
        upload = storage.bucket.return_value.blob.return_value.upload_from_string
        exported = pd.read_csv(io.StringIO(upload.call_args.args[0]))
        assert len(exported) == 130
        assert "Time (s) (predicted)" not in exported
        assert (exported["response_seconds"] == exported["Time (s)"]).all()
        assert set(exported["time_percentile"]) == {25, 75}
        for record in state["outliers"]:
            assert record["response_seconds"] == raw.at[record["row"] - 1, "Time (s)"]
            assert record["auto_rpr"] is None
            assert all(c["column"] != "Time (s)" for c in record["contributions"])

    def test_process_upload_local_chow_liu_survives_a_failed_export(self):
        """The export is best effort: a storage failure must not fail the job."""
        import worker

        csv_bytes = _make_survey_csv_bytes()
        mock_db, _job_ref, state, transitions = _make_mock_firestore_harness("cl-job-2")
        mock_storage = _make_mock_storage(csv_bytes)
        mock_storage.bucket.return_value.blob.return_value.upload_from_string.side_effect = (
            RuntimeError("bucket unavailable")
        )

        with patch.object(worker, "db", mock_db), \
             patch.object(worker.storage, "Client", return_value=mock_storage), \
             patch.object(worker, "is_job_canceled", return_value=False):
            msg = MagicMock()
            msg.message_id = "msg-cl-2"
            worker.process_upload_local(
                "cl-job-2", "test-bucket", "uploads/u1/survey.csv", msg,
                model_type="chow_liu",
            )

        assert transitions[-1] == "complete"
        assert state["resultsCsvPath"] is None
        assert len(state["outliers"]) == 100
        assert state["errorHistogram"]["totalRows"] == 130

    def test_process_upload_local_chow_liu_honors_cancellation(self):
        import worker

        csv_bytes = _make_survey_csv_bytes()
        mock_db, _job_ref, state, transitions = _make_mock_firestore_harness("cl-cancel")
        mock_storage = _make_mock_storage(csv_bytes)

        with patch.object(worker, "db", mock_db), \
             patch.object(worker.storage, "Client", return_value=mock_storage), \
             patch.object(worker, "is_job_canceled", return_value=True):
            msg = MagicMock()
            msg.message_id = "msg-cl-cancel"
            worker.process_upload_local(
                "cl-cancel",
                "test-bucket",
                "uploads/u1/survey.csv",
                msg,
                model_type="chow_liu",
            )

        assert transitions == ["processing", "training"]
        assert "outliers" not in state

    def test_callback_forwards_model_type_to_local_and_vertex(self):
        import worker

        payload = {
            "jobId": "job-cb-1",
            "bucket": "test-bucket",
            "file": "uploads/u1/survey.csv",
            "modelType": "chow_liu",
            "responseTimeColumn": "Time (s)",
        }
        msg = MagicMock()
        msg.message_id = "msg-cb-1"
        msg.data = json.dumps(payload).encode("utf-8")

        with patch.object(worker, "check_idempotency", return_value=False), \
             patch.object(worker, "mark_message_processed"), \
             patch.object(worker, "process_upload_local") as mock_local, \
             patch.object(worker, "_processing_mode", "local"):
            worker.callback(msg)
            mock_local.assert_called_once_with(
                "job-cb-1",
                "test-bucket",
                "uploads/u1/survey.csv",
                msg,
                model_preset=None,
                model_type="chow_liu",
                response_time_column="Time (s)",
            )

        with patch.object(worker, "check_idempotency", return_value=False), \
             patch.object(worker, "mark_message_processed"), \
             patch.object(worker, "process_upload_vertex") as mock_vertex, \
             patch.object(worker, "_processing_mode", "vertex"):
            worker.callback(msg)
            mock_vertex.assert_called_once_with(
                "job-cb-1",
                "test-bucket",
                "uploads/u1/survey.csv",
                msg,
                model_preset=None,
                model_type="chow_liu",
                response_time_column="Time (s)",
            )


class TestChowLiuVertexTask:
    def test_train_and_predict_accepts_model_type_and_runs_chow_liu(self):
        from train import task

        sig = inspect.signature(task.train_and_predict)
        assert "model_type" in sig.parameters

        csv_bytes = _make_survey_csv_bytes()
        mock_storage = _make_mock_storage(csv_bytes)
        captured_sets: list[dict] = []

        mock_doc = MagicMock()
        mock_doc.set.side_effect = lambda data, merge=False: captured_sets.append(data)
        mock_db = MagicMock()
        mock_db.collection.return_value.document.return_value = mock_doc

        with patch.dict(sys.modules, {"tensorflow": None}):
            with patch.object(task, "db", mock_db), \
                 patch.object(task.storage, "Client", return_value=mock_storage):
                task.train_and_predict(
                    "vertex-cl-1",
                    "test-bucket",
                    "uploads/u1/survey.csv",
                    model_type="chow_liu",
                )

        assert len(captured_sets) == 1
        result = captured_sets[0]
        assert result["status"] == "complete"
        assert result["modelType"] == "chow_liu"
        assert result["surveySignals"]["dependency"]["columns_used"] == 4
        assert len(result["outliers"]) == 100
        first = result["outliers"][0]
        assert "data" in first and "reconstruction_error" in first and "contributions" in first
        assert any(" -> " in str(v) for v in first["data"].values())

    def test_task_cli_source_accepts_model_type_flag(self):
        task_src = (Path(__file__).resolve().parents[1] / "train" / "task.py").read_text(
            encoding="utf-8"
        )
        assert "'--model-type'" in task_src or '"--model-type"' in task_src

def test_invalid_times_ties_and_signal_header_collisions():
    import worker
    from survey_review import build_review, review_row

    df = pd.DataFrame({"time": [20, 10, "10", 0, -1, None, "bad", np.inf],
                       "auto_rpr": range(8), "auto_rpr (signal)": range(8)})
    df.index = range(10, 18)
    summary, rows = build_review(df, ["auto_rpr"], "time")
    assert summary["timing"]["valid_rows"] == 3
    assert summary["timing"]["median_seconds"] == 10
    assert np.allclose(rows.time_percentile.iloc[:3], [250 / 3, 100 / 3, 100 / 3])
    for i in range(3, 8):
        record = review_row(rows, i)
        assert record["response_seconds"] is None and record["time_percentile"] is None
        json.dumps(record, allow_nan=False)
    df["reconstruction_error"] = range(8)
    out = worker.build_results_export(df, None, row_signals=rows)
    assert out["auto_rpr"].tolist() == list(reversed(range(8)))
    assert out["auto_rpr (signal 2)"].isna().all()
    assert "--response-time-column=Time (s)" in worker._build_vertex_training_args(
        "id", "bucket", "file", response_time_column="Time (s)"
    )
