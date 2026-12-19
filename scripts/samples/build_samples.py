#!/usr/bin/env python
"""
Build the pre-processed sample analyses shown on the web UI's landing page.

Each sample is one of the public survey datasets used to benchmark the
method. The script loads it with the repository's own dataset loader, scores
every respondent with the same Chow-Liu code path the worker runs for an
upload, and compares the scores with the survey's own attention check. The
result is written as static JSON that the SPA fetches directly:

    frontend/public/samples/index.json      catalog shown on the landing page
    frontend/public/samples/<id>.json       one analysis per dataset

No GPU or cloud credentials are needed and no neural model is trained; the
whole build takes well under a minute. The project requirements must be
installed, because the dataset definitions live in utils.py.

Usage
-----
    # CSVs go in data/ (gitignored), named as dataset/loader.py expects.
    # The YRBS file is tracked; the others come from the sources in SAMPLES.
    python scripts/samples/build_samples.py                      # rebuild what is published
    python scripts/samples/build_samples.py --only yrbs-2017     # rebuild one, keep the catalog
    python scripts/samples/build_samples.py --all --dry-run      # also score the datasets on hold

Which datasets are published
----------------------------
A sample page shows a short excerpt of row-level answers (the 25 most
atypical respondents, restricted to the questions that made each one stand
out). That is redistribution of the source data, and the page also reports
how well the scores agree with the survey's attention check. A dataset is
therefore written by default only when both of these hold:

* its source repository states a license that allows redistribution (read
  from each repository's own metadata on 2026-12-19, recorded in SAMPLES);
* the reference label is unambiguous and the repository's loader reproduces
  the row selection it is defined on.

Every other dataset carries a ``hold`` reason in SAMPLES and is built only
with --all, for local inspection. Clear the stated reason before committing
its output.

Attention-check labels
----------------------
The label rules (which column is the check, which answer counts as a pass,
and which raw rows the loader keeps) follow the evaluation harness used for
the published benchmark numbers. They are restated here in compact form so
this script stands alone. Row alignment is validated against the loader:
a mismatch in row count aborts the build instead of silently misaligning
labels and scores.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chow_liu_rank import CLTree, per_column_contributions_from_nll  # noqa: E402
from dataset.loader import DataLoader  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "frontend" / "public" / "samples"

TOP_ROWS = 25                # respondents listed on a sample page
TOP_CONTRIBUTIONS = 6        # questions shown per respondent
MAX_UNIQUE_VALUES = 9        # Rule of 9, same default as the upload path
PRECISION_AT = (25, 50, 100)


# ---------------------------------------------------------------------------
# Dataset catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    id: str                  # URL slug
    key: str                 # dataset key understood by DataLoader.load_data
    file: str                # expected file name under data/
    title: str
    topic: str
    population: str
    citation: str
    reference: str
    doi: str
    source_label: str
    source_url: str
    license: Optional[str]   # None = no license stated by the source
    license_url: Optional[str]
    check: str               # plain-language description of the reference label
    note: str = ""           # shown on the sample page
    hold: str = ""           # non-empty = not published by default, and why


SAMPLES = [
    Sample(
        id="yrbs-2017",
        key="sadc_2017",
        file="sadc_2017only_national_full.csv",
        title="Youth Risk Behavior Survey 2017",
        topic="Adolescent health behaviors",
        population="U.S. high school students (CDC national sample)",
        citation="Kann et al. (2018)",
        reference=(
            "Kann, L., et al. (2018). Youth Risk Behavior Surveillance, United States, 2017. "
            "MMWR Surveillance Summaries, 67(8)."
        ),
        doi="10.15585/mmwr.ss6708a1",
        source_label="CDC YRBSS",
        source_url="https://www.cdc.gov/yrbs/data/index.html",
        license="Public domain (U.S. Government work)",
        license_url="https://www.usa.gov/government-works",
        check=(
            "This survey has no attention check. The reference label is a screen for "
            "mischievous responders: students who claim at least three of six implausible "
            "extremes (eating carrots, salad or fruit, or drinking fruit juice four or more "
            "times a day; extreme height; extreme weight). Those six questions are withheld "
            "from the model, so it has to find these students from their other answers."
        ),
    ),
    Sample(
        id="alvarez-2019",
        key="inattentive",
        file="inattentive_users.csv",
        title="California political attitudes",
        topic="Political attitudes and policy preferences",
        population="California adults (online panel)",
        citation="Alvarez, Atkeson, Levin & Li (2019)",
        reference=(
            "Alvarez, R. M., Atkeson, L. R., Levin, I., & Li, Y. (2019). Paying attention to "
            "inattentive survey respondents. Political Analysis, 27(2), 145-162."
        ),
        doi="10.1017/pan.2018.57",
        source_label="Harvard Dataverse",
        source_url="https://doi.org/10.7910/DVN/TUUYLQ",
        license="CC0 1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        check=(
            "Three trap questions. The reference label marks respondents the source file "
            "classifies as inattentive (failed at least one of them)."
        ),
        hold=(
            "Respondents who failed a trap question were routed past later question blocks, "
            "so those questions are blank for them. With the loader's current column "
            "selection the score mostly reflects that skip pattern rather than response "
            "quality (AUC against the file's own inattentive label is about 0.20). Needs a "
            "column selection limited to questions everyone was asked."
        ),
    ),
    Sample(
        id="ogrady-2019",
        key="moral_data",
        file="moral_data.csv",
        title="Moral foundations questionnaire",
        topic="Moral foundations and prosocial behavior",
        population="U.S. business undergraduates",
        citation="O'Grady, Vandegrift, Wolek & Burr (2019)",
        reference=(
            "O'Grady, T., Vandegrift, D., Wolek, M., & Burr, G. (2019). On the determinants of "
            "other-regarding behavior: Field tests of the moral foundations questionnaire. "
            "Journal of Research in Personality, 81, 224-237."
        ),
        doi="10.1016/j.jrp.2019.06.008",
        source_label="Mendeley Data",
        source_url="https://data.mendeley.com/datasets/sbmwmsynxk",
        license="CC BY-NC 3.0",
        license_url="https://creativecommons.org/licenses/by-nc/3.0/",
        check=(
            "The questionnaire embeds an attention item with one correct answer. The "
            "reference label marks respondents who got it wrong or skipped it."
        ),
    ),
    Sample(
        id="buchanan-2018",
        key="bot_bot_mturk",
        file="Bot_Bot_Bot__MTURK.csv",
        title="Low-quality responding on MTurk",
        topic="Psychological scale with response-quality indicators",
        population="Online adults (Amazon Mechanical Turk)",
        citation="Buchanan & Scofield (2018)",
        reference=(
            "Buchanan, E. M., & Scofield, J. E. (2018). Methods to detect low quality data and "
            "its implication for psychological research. Behavior Research Methods, 50, 2586-2596."
        ),
        doi="10.3758/s13428-018-1035-6",
        source_label="OSF",
        source_url="https://osf.io/x6t8a/",
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        check=(
            "One item told respondents which answer to pick. The reference label marks "
            "respondents who picked anything else."
        ),
    ),
    Sample(
        id="pennycook-2020",
        key="pennycook_1",
        file="Pennycook et al._Study 1.csv",
        title="COVID-19 headline accuracy",
        topic="Judging the accuracy of COVID-19 news headlines",
        population="U.S. adults (online panel)",
        citation="Pennycook, McPhetres, Zhang, Lu & Rand (2020)",
        reference=(
            "Pennycook, G., McPhetres, J., Zhang, Y., Lu, J. G., & Rand, D. G. (2020). Fighting "
            "COVID-19 misinformation on social media: Experimental evidence for a scalable "
            "accuracy-nudge intervention. Psychological Science, 31(7), 770-780."
        ),
        doi="10.1177/0956797620939054",
        source_label="OSF",
        source_url="https://osf.io/7d3xh/",
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        check=(
            "The first of the study's four screener questions: a multi-select item that is "
            "passed only by ticking exactly the two boxes the instructions name. More than "
            "half of the respondents fail it, which makes this the hardest of these surveys "
            "for any detector."
        ),
        note="Study 1, first experimental condition (212 respondents).",
        hold=(
            "dataset/loader.py does not load this file as archived (it drops the response-time "
            "columns it then needs, and keeps all four conditions instead of the first)."
        ),
    ),
    # --- Held back: built only with --all (see module docstring) ------------
    Sample(
        id="moss-2023",
        key="mturk_ethics",
        file="ethics.csv",
        title="Crowdworker wages and fairness",
        topic="Crowdworker financial dependence and platform fairness",
        population="U.S. Amazon Mechanical Turk workers",
        citation="Moss, Rosenzweig, Robinson, Jaffe & Litman (2023)",
        reference=(
            "Moss, A. J., Rosenzweig, C., Robinson, J., Jaffe, S. N., & Litman, L. (2023). Is it "
            "ethical to use Mechanical Turk for behavioral research? Behavior Research Methods, "
            "55, 4048-4067."
        ),
        doi="10.3758/s13428-022-02005-0",
        source_label="OSF",
        source_url="https://osf.io/8nhyz/",
        license=None,
        license_url=None,
        check="The first of two screener questions; the label marks respondents who did not pass it.",
        hold="Public on OSF, but the project states no license.",
    ),
    Sample(
        id="mastroianni-2022",
        key="public_opinion",
        file="public_opinion.csv",
        title="Perceived change in public opinion",
        topic="Perceptions of long-term change in societal attitudes",
        population="U.S. adults (Prolific)",
        citation="Mastroianni & Dana (2022)",
        reference=(
            "Mastroianni, A. M., & Dana, J. (2022). Widespread misperceptions of long-term "
            "attitude change. PNAS, 119(11), e2107260119."
        ),
        doi="10.1073/pnas.2107260119",
        source_label="OSF",
        source_url="https://osf.io/wud9a/",
        license=None,
        license_url=None,
        check="An attention slider; the label marks respondents who left it at its default position.",
        hold=(
            "Public on OSF, but the project states no license. Also, this rule labels 94% of "
            "respondents as inattentive; whether a slider value of 1 means passed or failed "
            "should be confirmed against the study's codebook first."
        ),
    ),
    Sample(
        id="uhalt-2020",
        key="attention_check",
        file="attention_check.csv",
        title="Big Five personality inventory",
        topic="Personality traits (Big Five)",
        population="Online adult participants",
        citation="Uhalt (2020)",
        reference="Uhalt, J. (2020). Attention checks and response quality. OSF.",
        doi="10.17605/osf.io/uz872",
        source_label="OSF",
        source_url="https://osf.io/uz872/",
        license=None,
        license_url=None,
        check="The label marks respondents who failed the embedded attention check.",
        hold="The source project is no longer public.",
    ),
    Sample(
        id="ivanov-2021",
        key="racial_data",
        file="racial_data.csv",
        title="Decarceration attitudes during COVID-19",
        topic="COVID-19 decarceration attitudes and racial resentment",
        population="U.S. Amazon Mechanical Turk workers",
        citation="Ivanov, Novisky & Vogel (2021)",
        reference=(
            "Ivanov, S., Novisky, M. A., & Vogel, M. (2021). Racial resentment, empathy, and "
            "support for release during COVID-19. Socius, 7."
        ),
        doi="10.1177/23780231211005222",
        source_label="Socius replication materials",
        source_url="https://doi.org/10.1177/23780231211005222",
        license=None,
        license_url=None,
        check="The first of two attention checks; the label marks respondents who did not pass it.",
        hold="No public data repository with a stated license was identified.",
    ),
]

# Questions that define the YRBS reference label. They are removed from the
# model input so the label is not predicted from its own ingredients.
YRBS_LABEL_COLUMNS = [
    "carrot_eating",
    "green _salad_eating",
    "fruit_juice_drinking",
    "fruit_eating",
    "stheight_cat",
    "stweight_cat",
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _loader(key: str) -> DataLoader:
    # Imported lazily: utils pulls in the plotting / TensorFlow stack, which
    # is only needed for the column configuration it holds.
    from utils import define_necessary_elements

    dc, rc, ic, adc, arc, aic = define_necessary_elements(key, None, None, None)
    return DataLoader(
        dc, rc, ic,
        additional_drop_columns=adc,
        additional_rename_columns=arc,
        additional_columns_of_interest=aic,
    )


def _interest_columns(key: str, raw: pd.DataFrame) -> list:
    from utils import define_necessary_elements

    _, _, interest, _, _, _ = define_necessary_elements(key, None, None, None)
    columns = list(raw.columns)
    names = []
    for col in interest:
        if isinstance(col, int):
            if col < len(columns):
                names.append(columns[col])
        elif col in columns:
            names.append(col)
    return names


def _float_to_int(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include="float").columns:
        values = df[col].dropna()
        if len(values) and (values % 1 == 0).all():
            df[col] = df[col].astype("Int64")
    return df


def _survivor_index(key: str, raw: pd.DataFrame) -> pd.Index:
    """Raw-file row positions the loader keeps, in scoring order."""
    if key in ("attention_check", "inattentive", "public_opinion", "mturk_ethics"):
        return raw.index
    if key == "pennycook_1":
        return raw.index[pd.to_numeric(raw["Condition"], errors="coerce") == 1]
    if key == "bot_bot_mturk":
        return raw.index[pd.to_numeric(raw["Q6"], errors="coerce").notnull()]
    interest = _interest_columns(key, raw)
    if key == "moral_data":
        selected = _float_to_int(raw[interest].copy())
        selected = selected[selected["complete"] == 1].drop(columns=["complete"])
        return selected.dropna().index
    if key == "racial_data":
        selected = _float_to_int(raw[interest].copy())
        selected = selected[selected["Finished"] == "1. True"].drop(columns=["Finished"])
        return selected.dropna().index
    raise KeyError(f"no row rule for dataset {key!r}")


def _norm(value):
    """NaN-safe string form, so 7, 7.0 and '7' compare equal."""
    if value is None or (np.ndim(value) == 0 and pd.isna(value)):
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    return str(value).strip()


def _failed(column: pd.Series, correct) -> np.ndarray:
    """True where the answer differs from the correct one (blank = failed)."""
    want = _norm(correct)
    return np.array([_norm(v) != want for v in column])


def _equals(column: pd.Series, flagged) -> np.ndarray:
    """True where the answer equals the flagged value (blank = not flagged)."""
    want = _norm(flagged)
    return np.array([_norm(v) == want for v in column])


def _pennycook_screen_1(labels: pd.DataFrame) -> np.ndarray:
    answer_key = [0, 0, 0, 1, 0, 0, 1, 0, 0]
    passed = np.ones(len(labels), dtype=bool)
    for i, want in enumerate(answer_key, start=1):
        ticked = (labels[f"screen1_{i}"] == 1).to_numpy()
        passed &= ticked == bool(want)
    return ~passed


LABEL_RULES: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "attention_check": lambda d: _failed(d["Attention_Check"], "Passed"),
    # The file's own classification: filter == "fail" is exactly the rows its
    # type.TQ2_TQ3_comb column calls "Inattentive" (975 of 2,725).
    "inattentive": lambda d: _equals(d["filter"], "fail"),
    "racial_data": lambda d: _failed(d["attn1"], "1. Passed"),
    "moral_data": lambda d: _failed(d["attention"], 1),
    "public_opinion": lambda d: _equals(d["attention_1"], 1),
    "bot_bot_mturk": lambda d: _failed(d["Q6_15"], 7),
    "mturk_ethics": lambda d: _failed(d["Screener_One"], "Passed"),
    "pennycook_1": _pennycook_screen_1,
}


def load_sample(sample: Sample):
    """
    Returns (model_df, labels, row_numbers).

    model_df     cleaned categorical frame the tree is fitted on
    labels       1 where the respondent is flagged by the reference check
    row_numbers  1-based data-row number of each respondent in the source file
    """
    loader = _loader(sample.key)

    if sample.key == "sadc_2017":
        data, _ = loader.load_data(sample.key)
        labels = loader.find_outlier_data_sadc_2017(sample.key, "outlier").to_numpy().astype(int)
        if len(labels) != len(data):
            raise AssertionError("YRBS label rows do not match the scored rows")
        row_numbers = np.asarray(data.index) + 1
        data = data.drop(columns=[c for c in YRBS_LABEL_COLUMNS if c in data.columns])
    else:
        data, _ = loader.load_data(sample.key)
        raw = pd.read_csv(REPO_ROOT / "data" / sample.file, encoding="latin1", low_memory=False)
        keep = _survivor_index(sample.key, raw)
        if len(keep) != len(data):
            raise AssertionError(
                f"{sample.key}: {len(keep)} labelled rows but the loader scores {len(data)}; "
                "the row rule is out of sync with dataset/loader.py"
            )
        labels = LABEL_RULES[sample.key](raw.loc[keep].reset_index(drop=True)).astype(int)
        row_numbers = np.asarray(keep) + 1

    model_df = data.reset_index(drop=True).fillna("missing").astype(str)
    kept = [c for c in model_df.columns if 1 < model_df[c].nunique() <= MAX_UNIQUE_VALUES]
    return model_df[kept], labels, row_numbers


# ---------------------------------------------------------------------------
# Scoring and summaries
# ---------------------------------------------------------------------------


def auc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Rank-based ROC AUC with average ranks for ties (no sklearn needed)."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    u = ranks[labels == 1].sum() - positives * (positives + 1) / 2.0
    return float(u / (positives * negatives))


def _clean(value):
    """JSON-safe scalar."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    return value


def analyze(sample: Sample) -> dict:
    model_df, labels, row_numbers = load_sample(sample)
    n_rows, n_cols = model_df.shape

    tree = CLTree(alpha=1.0).fit(model_df, mi_subsample=10000, random_state=42)
    per_column_nll = tree.per_column_nll(model_df)
    scores = per_column_nll.mean(axis=1)

    # Stable descending order, so ties resolve the same way on every run.
    order = np.argsort(-scores, kind="mergesort")
    flagged = int(labels.sum())
    base_rate = flagged / n_rows

    shares = {
        col: model_df[col].value_counts(normalize=True).to_dict() for col in model_df.columns
    }

    outliers = []
    for rank, pos in enumerate(order[:TOP_ROWS], start=1):
        contributions = per_column_contributions_from_nll(per_column_nll[pos], tree.columns)
        outliers.append(
            {
                "rank": rank,
                "row": int(row_numbers[pos]),
                "reconstruction_error": round(float(scores[pos]), 4),
                "flagged_by_check": bool(labels[pos]),
                "contributions": [
                    {
                        "column": col,
                        "percentage": round(float(pct), 2),
                        "value": model_df.iloc[pos][col],
                        "share": round(float(shares[col].get(model_df.iloc[pos][col], 0.0)), 4),
                    }
                    for col, pct in contributions[:TOP_CONTRIBUTIONS]
                ],
            }
        )

    precision = []
    for k in PRECISION_AT:
        if k > n_rows // 2:
            continue
        hits = int(labels[order[:k]].sum())
        precision.append(
            {
                "k": k,
                "flagged": hits,
                "precision": round(hits / k, 4),
                "lift": round((hits / k) / base_rate, 2) if base_rate > 0 else None,
            }
        )

    # Share of all check-flagged respondents found among the most atypical.
    captured = []
    for fraction in (0.1, 0.2):
        k = max(1, int(round(fraction * n_rows)))
        hits = int(labels[order[:k]].sum())
        captured.append(
            {
                "fraction": fraction,
                "respondents": k,
                "flagged": hits,
                "share": round(hits / flagged, 4) if flagged else None,
            }
        )

    # Check-failure rate by atypicality decile (1 = most atypical tenth).
    deciles = []
    for i, chunk in enumerate(np.array_split(order, 10), start=1):
        deciles.append(
            {
                "decile": i,
                "respondents": int(len(chunk)),
                "rate": round(float(labels[chunk].mean()), 4) if len(chunk) else None,
            }
        )

    return {
        "id": sample.id,
        "title": sample.title,
        "topic": sample.topic,
        "population": sample.population,
        "citation": sample.citation,
        "reference": sample.reference,
        "doi": sample.doi,
        "sourceLabel": sample.source_label,
        "sourceUrl": sample.source_url,
        "license": sample.license,
        "licenseUrl": sample.license_url,
        "note": sample.note,
        "modelType": "chow_liu",
        "stats": {
            "total_rows": n_rows,
            "analyzed_columns": n_cols,
            "columns": [
                {"name": col, "unique_values": int(model_df[col].nunique())}
                for col in model_df.columns
            ],
        },
        "validation": {
            "check": sample.check,
            "flagged": flagged,
            "baseRate": round(base_rate, 4),
            "auc": _clean(round(auc(labels, scores), 4)) if auc(labels, scores) is not None else None,
            "precisionAt": precision,
            "captured": captured,
            "deciles": deciles,
        },
        "outliers": outliers,
    }


def catalog_entry(result: dict) -> dict:
    top = result["outliers"]
    return {
        "id": result["id"],
        "title": result["title"],
        "topic": result["topic"],
        "population": result["population"],
        "citation": result["citation"],
        "license": result["license"],
        "rows": result["stats"]["total_rows"],
        "columns": result["stats"]["analyzed_columns"],
        "auc": result["validation"]["auc"],
        "baseRate": result["validation"]["baseRate"],
        "topRows": len(top),
        "topRowsFlagged": sum(1 for row in top if row["flagged_by_check"]),
    }


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--all", action="store_true",
        help="also build the datasets on hold (local inspection only; do not commit the output)",
    )
    parser.add_argument("--only", action="append", default=[], help="sample id to build (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="print the summary, write nothing")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    selected = [
        s for s in SAMPLES
        if (not args.only or s.id in args.only) and (args.all or not s.hold)
    ]
    unknown = set(args.only) - {s.id for s in SAMPLES}
    if unknown:
        parser.error(f"unknown sample id(s): {', '.join(sorted(unknown))}")

    results = []
    failures = []
    missing = []
    for sample in selected:
        if not (REPO_ROOT / "data" / sample.file).exists():
            print(f"skip  {sample.id:<18} data/{sample.file} not found")
            if not sample.hold:
                missing.append(sample.id)
            continue
        try:
            result = analyze(sample)
        except Exception as exc:  # noqa: BLE001 - report and keep going
            failures.append(sample.id)
            print(f"FAIL  {sample.id:<18} {type(exc).__name__}: {exc}")
            continue
        results.append(result)
        v = result["validation"]
        entry = catalog_entry(result)
        print(
            f"built {sample.id:<18} rows={entry['rows']:>6} cols={entry['columns']:>3} "
            f"flagged={v['flagged']:>5} ({v['baseRate']:.1%})  AUC={v['auc']:.3f}  "
            f"top{entry['topRows']}: {entry['topRowsFlagged']} flagged  "
            f"top10%: {v['captured'][0]['share']:.0%} of flagged"
        )

    if failures and not args.all:
        # A dataset cleared for publication must build; anything else would
        # leave a stale file behind for it.
        print(f"failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0
    if args.all:
        parser.error("--all is for inspection; combine it with --dry-run")
    if missing and not args.only:
        # A full run rewrites the catalog from what it built, so building
        # only part of it would drop the rest from the landing page.
        print(
            f"data missing for: {', '.join(missing)}. Add the files to data/ or "
            "rebuild a single sample with --only.",
            file=sys.stderr,
        )
        return 1
    if not results:
        print("nothing built; no files written", file=sys.stderr)
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    for result in results:
        _write_json(args.output / f"{result['id']}.json", result)
    if not args.only:
        # The catalog lists exactly what this run produced, so a partial
        # (--only) run never truncates it.
        _write_json(args.output / "index.json", {"samples": [catalog_entry(r) for r in results]})
    print(f"wrote {len(results)} sample(s) to {args.output.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
