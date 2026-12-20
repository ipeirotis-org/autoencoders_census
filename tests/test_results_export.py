"""Tests for the results-page helpers in worker.py: the score histogram and
the full per-row CSV export."""

import io

import numpy as np
import pandas as pd

import worker
from features.transform import Table2Vector


class TestBuildErrorHistogram:
    def test_bins_every_finite_score(self):
        scores = np.concatenate([np.full(95, 0.1), np.full(5, 0.9)])
        histogram = worker.build_error_histogram(scores, scores[-5:])
        assert histogram["totalRows"] == 100
        assert sum(histogram["counts"]) == 100
        assert len(histogram["counts"]) == worker.RESULTS_HISTOGRAM_BINS
        assert len(histogram["binEdges"]) == worker.RESULTS_HISTOGRAM_BINS + 1
        assert histogram["binEdges"][0] == 0.1
        assert histogram["binEdges"][-1] == 0.9
        assert histogram["outlierThreshold"] == 0.9

    def test_ignores_non_finite_scores(self):
        histogram = worker.build_error_histogram([0.2, np.nan, np.inf, 0.4])
        assert histogram["totalRows"] == 2
        assert "outlierThreshold" not in histogram

    def test_returns_none_without_a_finite_score(self):
        assert worker.build_error_histogram([np.nan, np.inf]) is None
        assert worker.build_error_histogram([]) is None

    def test_values_are_plain_python_numbers(self):
        """Firestore rejects numpy scalars."""
        histogram = worker.build_error_histogram(np.array([0.1, 0.2, 0.3]), np.array([0.3]))
        assert all(type(v) is float for v in histogram["binEdges"])
        assert all(type(v) is int for v in histogram["counts"])
        assert type(histogram["totalRows"]) is int
        assert type(histogram["outlierThreshold"]) is float


class TestBuildResultsExport:
    def _frame(self):
        return pd.DataFrame({
            "respondent": ["r1", "r2", "r3"],
            "q1": ["a", "b", "a"],
            "age": [31, -4, 52],
            "reconstruction_error": [0.2, 0.9, 0.5],
        })

    def test_keeps_every_uploaded_column_and_sorts_by_score(self):
        predicted = pd.DataFrame({"q1": ["a", "a", "a"]})
        export = worker.build_results_export(self._frame(), predicted)
        assert list(export.columns) == [
            "row", "respondent", "q1", "q1 (predicted)", "age", "reconstruction_error",
        ]
        # Most anomalous first, each row still carrying its place in the file.
        assert list(export["row"]) == [2, 3, 1]
        assert list(export["respondent"]) == ["r2", "r3", "r1"]
        assert list(export["q1 (predicted)"]) == ["a", "a", "a"]

    def test_works_without_predictions(self):
        export = worker.build_results_export(self._frame(), None)
        assert list(export.columns) == ["row", "respondent", "q1", "age", "reconstruction_error"]

    def test_row_header_never_collides_with_an_uploaded_column(self):
        frame = self._frame().rename(columns={"respondent": "row"})
        export = worker.build_results_export(frame, None)
        assert list(export.columns)[:2] == ["row_in_file", "row"]
        assert list(export["row_in_file"]) == [2, 3, 1]

    def test_prediction_header_never_overwrites_an_uploaded_column(self):
        """An upload may already hold a column called "<col> (predicted)"."""
        for uploaded_first in (False, True):
            order = ["q1 (predicted)", "q1"] if uploaded_first else ["q1", "q1 (predicted)"]
            frame = pd.DataFrame({
                "q1": ["a", "b", "a"],
                "q1 (predicted)": ["theirs-1", "theirs-2", "theirs-3"],
                "reconstruction_error": [0.2, 0.9, 0.5],
            })[order + ["reconstruction_error"]]
            predicted = pd.DataFrame({"q1": ["m1", "m2", "m3"]})

            export = worker.build_results_export(frame, predicted)

            assert sorted(export.columns) == sorted(
                ["row", "q1", "q1 (predicted)", "q1 (predicted 2)", "reconstruction_error"]
            )
            assert len(set(export.columns)) == len(export.columns)
            # The uploaded column keeps its header and its values ...
            assert list(export["q1 (predicted)"]) == ["theirs-2", "theirs-3", "theirs-1"]
            # ... and the model's values sit right after the column they describe.
            assert list(export["q1 (predicted 2)"]) == ["m2", "m3", "m1"]
            names = list(export.columns)
            assert names.index("q1 (predicted 2)") == names.index("q1") + 1

    def test_prediction_headers_stay_distinct_when_both_columns_are_modelled(self):
        frame = pd.DataFrame({
            "q1": ["a", "b"],
            "q1 (predicted)": ["c", "d"],
            "q1 (predicted 2)": ["e", "f"],
            "reconstruction_error": [0.9, 0.1],
        })
        predicted = pd.DataFrame({"q1": ["m1", "m2"], "q1 (predicted)": ["n1", "n2"]})

        export = worker.build_results_export(frame, predicted)

        assert list(export.columns) == [
            "row", "q1", "q1 (predicted 3)", "q1 (predicted)",
            "q1 (predicted) (predicted)", "q1 (predicted 2)", "reconstruction_error",
        ]
        assert list(export["q1 (predicted 3)"]) == ["m1", "m2"]
        assert list(export["q1 (predicted) (predicted)"]) == ["n1", "n2"]
        assert list(export["q1 (predicted 2)"]) == ["e", "f"]

    def test_escapes_formula_cells_and_headers_but_not_numbers(self):
        frame = pd.DataFrame({
            "=cmd": ["=1+1", "@sum", "plain"],
            "delta": [-1.5, 2.0, -3.0],
            "reconstruction_error": [0.3, 0.2, 0.1],
        })
        export = worker.build_results_export(frame, None)
        assert "'=cmd" in export.columns
        assert list(export["'=cmd"]) == ["'=1+1", "'@sum", "plain"]
        # A negative number is data, not a formula.
        assert list(export["delta"]) == [-1.5, 2.0, -3.0]

    def test_missing_cells_are_written_empty(self):
        frame = pd.DataFrame({
            "q1": ["a", None, "b"],
            "reconstruction_error": [0.3, 0.2, 0.1],
        })
        text = worker.build_results_export(frame, None).to_csv(index=False)
        parsed = pd.read_csv(io.StringIO(text))
        assert parsed["q1"].isna().tolist() == [False, True, False]
        assert "nan" not in text.lower()


class TestWriteResultsCsv:
    def test_uploads_to_the_path_the_api_streams(self):
        class Blob:
            def upload_from_string(self, data, content_type=None):
                self.data, self.content_type = data, content_type

        class Bucket:
            def __init__(self):
                self.names, self.last = [], Blob()

            def blob(self, name):
                self.names.append(name)
                return self.last

        bucket = Bucket()
        frame = pd.DataFrame({"q1": ["a", "b"], "reconstruction_error": [0.1, 0.4]})
        path = worker.write_results_csv(bucket, "job-123", frame, None)
        assert path == "results/job-123.csv" == worker.results_csv_path_for("job-123")
        assert bucket.names == ["results/job-123.csv"]
        assert bucket.last.content_type == "text/csv"
        assert bucket.last.data.splitlines()[0] == "row,q1,reconstruction_error"

    def test_a_storage_failure_is_reported_as_none(self):
        class Bucket:
            def blob(self, name):
                raise RuntimeError("no bucket")

        frame = pd.DataFrame({"q1": ["a"], "reconstruction_error": [0.1]})
        assert worker.write_results_csv(Bucket(), "job-123", frame, None) is None


class TestDecodePredictions:
    """Decoded labels are display detail; they must never cost a job its results."""

    def _vectorized(self):
        # One column name is a prefix of the other's one-hot block.
        frame = pd.DataFrame({
            "q": ["a", "b", "a", "b"],
            "q__extra": ["x", "y", "y", "x"],
        })
        vectorizer = Table2Vector({"q": "categorical", "q__extra": "categorical"})
        return frame, vectorizer, vectorizer.vectorize_table(frame)

    def test_decodes_columns_whose_names_share_a_prefix(self):
        frame, vectorizer, vectorized = self._vectorized()
        decoded = worker.decode_predictions(
            vectorizer, vectorized.to_numpy(), vectorized.columns, vectorized.index, "job-1",
        )
        assert decoded is not None
        pd.testing.assert_frame_equal(decoded[["q", "q__extra"]], frame, check_dtype=False)
        assert worker.predicted_value(decoded, 1, "q") == "b"
        assert worker.predicted_value(decoded, 1, "q__extra") == "y"

    def test_a_decoding_failure_is_reported_as_none(self):
        class Broken:
            def tabularize_vector(self, _):
                raise ValueError("X has 4 features, but OneHotEncoder is expecting 2")

        decoded = worker.decode_predictions(Broken(), np.zeros((2, 2)), ["a", "b"], [0, 1], "job-1")
        assert decoded is None

    def test_no_prediction_without_a_decoded_frame_or_column(self):
        assert worker.predicted_value(None, 0, "q") is None
        assert worker.predicted_value(pd.DataFrame({"q": ["a"]}), 0, "other") is None
