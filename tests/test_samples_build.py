"""
Tests for the pre-processed sample analyses (scripts/samples/build_samples.py)
and the JSON committed under frontend/public/samples/.

The committed files are what the landing page serves, so most of these tests
read them directly: they must stay consistent with the catalog, with the
builder's publication rules, and with what the scoring code produces today.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "frontend" / "public" / "samples"
BUILDER_PATH = REPO_ROOT / "scripts" / "samples" / "build_samples.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_samples", BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load_builder()


@pytest.fixture(scope="module")
def catalog():
    return json.loads((SAMPLES_DIR / "index.json").read_text(encoding="utf-8"))["samples"]


def _sample(sample_id):
    return json.loads((SAMPLES_DIR / f"{sample_id}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# AUC helper
# ---------------------------------------------------------------------------


class TestAuc:
    def test_perfect_separation(self, builder):
        assert builder.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0

    def test_inverted_scores(self, builder):
        assert builder.auc(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1])) == 0.0

    def test_ties_count_half(self, builder):
        assert builder.auc(np.array([0, 1, 0, 1]), np.array([1.0, 1.0, 1.0, 1.0])) == 0.5

    def test_matches_pairwise_definition(self, builder):
        rng = np.random.RandomState(0)
        labels = (rng.rand(200) < 0.2).astype(int)
        scores = np.round(rng.rand(200), 1)  # coarse, so there are ties
        pos, neg = scores[labels == 1], scores[labels == 0]
        wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        assert builder.auc(labels, scores) == pytest.approx(wins / (len(pos) * len(neg)))

    def test_one_class_only_is_undefined(self, builder):
        assert builder.auc(np.zeros(5, dtype=int), np.arange(5.0)) is None
        assert builder.auc(np.ones(5, dtype=int), np.arange(5.0)) is None


# ---------------------------------------------------------------------------
# Catalog and publication rules
# ---------------------------------------------------------------------------


class TestCatalog:
    def test_sample_ids_are_unique_url_slugs(self, builder):
        ids = [s.id for s in builder.SAMPLES]
        assert len(ids) == len(set(ids))
        for sample_id in ids:
            assert sample_id == sample_id.lower()
            assert all(ch.isalnum() or ch == "-" for ch in sample_id)

    def test_published_samples_are_exactly_those_not_on_hold(self, builder, catalog):
        publishable = [s.id for s in builder.SAMPLES if not s.hold]
        assert [entry["id"] for entry in catalog] == publishable

    def test_no_stray_sample_files(self, catalog):
        expected = {"index.json"} | {f"{entry['id']}.json" for entry in catalog}
        assert {path.name for path in SAMPLES_DIR.glob("*.json")} == expected

    def test_published_samples_state_a_license_and_source(self, builder):
        for sample in builder.SAMPLES:
            if sample.hold:
                continue
            assert sample.license, sample.id
            assert sample.source_url.startswith("https://"), sample.id
            assert sample.check, sample.id

    def test_every_sample_has_a_label_rule(self, builder):
        for sample in builder.SAMPLES:
            if sample.key == "sadc_2017":
                continue  # labelled by the loader's own YRBS rule
            assert sample.key in builder.LABEL_RULES, sample.id

    def test_catalog_entries_match_their_sample_files(self, catalog):
        for entry in catalog:
            sample = _sample(entry["id"])
            assert sample["id"] == entry["id"]
            assert sample["title"] == entry["title"]
            assert sample["stats"]["total_rows"] == entry["rows"]
            assert sample["stats"]["analyzed_columns"] == entry["columns"]
            assert sample["validation"]["auc"] == entry["auc"]
            assert sample["validation"]["baseRate"] == entry["baseRate"]
            assert len(sample["outliers"]) == entry["topRows"]
            flagged = sum(1 for row in sample["outliers"] if row["flagged_by_check"])
            assert flagged == entry["topRowsFlagged"]


# ---------------------------------------------------------------------------
# Committed sample files
# ---------------------------------------------------------------------------


class TestSampleFiles:
    @pytest.fixture(params=["yrbs-2017", "ogrady-2019", "buchanan-2018"])
    def sample(self, request):
        return _sample(request.param)

    def test_listed_rows_are_ranked_and_capped(self, builder, sample):
        rows = sample["outliers"]
        assert 0 < len(rows) <= builder.TOP_ROWS
        assert [row["rank"] for row in rows] == list(range(1, len(rows) + 1))
        scores = [row["reconstruction_error"] for row in rows]
        assert scores == sorted(scores, reverse=True)
        # `row` counts rows in the source file, which can hold more rows
        # than were scored (the loader drops some), so it has no upper bound
        # here.
        assert all(isinstance(row["row"], int) and row["row"] >= 1 for row in rows)
        assert len({row["row"] for row in rows}) == len(rows)

    def test_rows_carry_only_the_contributing_answers(self, builder, sample):
        # A sample page republishes an excerpt of the source data. It is
        # limited to the answers that explain each listed row; whole rows
        # must never be written.
        analyzed = {col["name"] for col in sample["stats"]["columns"]}
        allowed_keys = {"rank", "row", "reconstruction_error", "flagged_by_check", "contributions"}
        for row in sample["outliers"]:
            assert set(row) == allowed_keys
            contributions = row["contributions"]
            assert 1 <= len(contributions) <= builder.TOP_CONTRIBUTIONS
            shares = [item["percentage"] for item in contributions]
            assert shares == sorted(shares, reverse=True)
            assert sum(shares) <= 100.0 + 1e-6
            for item in contributions:
                assert item["column"] in analyzed
                assert isinstance(item["value"], str)
                assert 0.0 < item["share"] <= 1.0

    def test_validation_numbers_are_consistent(self, sample):
        validation = sample["validation"]
        total = sample["stats"]["total_rows"]
        flagged = validation["flagged"]
        assert 0 < flagged < total
        assert validation["baseRate"] == pytest.approx(flagged / total, abs=1e-4)
        assert 0.0 <= validation["auc"] <= 1.0

        deciles = validation["deciles"]
        assert [d["decile"] for d in deciles] == list(range(1, 11))
        assert sum(d["respondents"] for d in deciles) == total
        # The decile rates are a breakdown of the same flagged respondents.
        rebuilt = sum(d["rate"] * d["respondents"] for d in deciles)
        assert rebuilt == pytest.approx(flagged, abs=0.01 * total / 10 + 1)

        for item in validation["precisionAt"]:
            assert 0 <= item["flagged"] <= item["k"]
            assert item["precision"] == pytest.approx(item["flagged"] / item["k"], abs=1e-4)
        for item in validation["captured"]:
            assert 0 <= item["flagged"] <= flagged
            assert item["share"] == pytest.approx(item["flagged"] / flagged, abs=1e-4)

        at_25 = next(item for item in validation["precisionAt"] if item["k"] == 25)
        listed = sum(1 for row in sample["outliers"] if row["flagged_by_check"])
        assert listed == at_25["flagged"]

    def test_stats_describe_the_analyzed_columns(self, sample):
        columns = sample["stats"]["columns"]
        assert len(columns) == sample["stats"]["analyzed_columns"]
        # Rule of 9: only columns with 2 to 9 distinct answers are modelled.
        assert all(2 <= col["unique_values"] <= 9 for col in columns)
        assert sample["modelType"] == "chow_liu"


# ---------------------------------------------------------------------------
# The committed YRBS sample is what the code produces today
# ---------------------------------------------------------------------------


class TestYrbsRebuild:
    """
    The YRBS file is tracked, so its sample can be rebuilt in CI. A change to
    the loader or the Chow-Liu scoring that moves the result shows up here.
    If that change is intended, regenerate the samples and commit them:

        python scripts/samples/build_samples.py
    """

    @pytest.fixture(scope="class")
    def rebuilt(self, builder):
        sample = next(s for s in builder.SAMPLES if s.id == "yrbs-2017")
        if not (REPO_ROOT / "data" / sample.file).exists():
            pytest.skip(f"data/{sample.file} is not available")
        return builder.analyze(sample)

    def test_label_columns_are_not_modelled(self, builder, rebuilt):
        modelled = {col["name"] for col in rebuilt["stats"]["columns"]}
        assert modelled.isdisjoint(builder.YRBS_LABEL_COLUMNS)

    def test_matches_the_committed_sample(self, rebuilt):
        committed = _sample("yrbs-2017")
        assert rebuilt["stats"]["total_rows"] == committed["stats"]["total_rows"]
        assert rebuilt["stats"]["analyzed_columns"] == committed["stats"]["analyzed_columns"]
        assert rebuilt["validation"]["flagged"] == committed["validation"]["flagged"]
        assert rebuilt["validation"]["auc"] == pytest.approx(committed["validation"]["auc"], abs=0.005)
        # Row order can flip between near-ties across platforms; a real change
        # in the scoring replaces most of the list.
        same_rows = {row["row"] for row in rebuilt["outliers"]} & {
            row["row"] for row in committed["outliers"]
        }
        assert len(same_rows) >= 20
