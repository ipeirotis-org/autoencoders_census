"""Regenerate the aggregate AUCs for Aletheia's instruction experiments.

Run from the repository root with NumPy and pandas installed:
    python scripts/samples/build_experiment_benchmarks.py /path/to/replication

The replication folder contains inputs/Aletheia_*.csv (response_id plus 60
raw answers in the original scoring order) and results/rankings_<N>.csv
(assignment and method scores from the replication's benchmark.py). The
published model scores are reused. Auto-RPR runs on answers alone. Each
survey's common sample requires scores on every listed method for that
survey. Only aggregate counts and ROC AUCs are written to the web app.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from survey_signals import analyze_signals  # noqa: E402

OUTPUT = ROOT / "frontend/client/utils/experimentScores.ts"
INPUTS = {
    481: "Aletheia_BFI4_481",
    300: "Aletheia_BigFive",
    605: "Aletheia_HEXACO_605",
    450: "Aletheia_HEXACO_450",
    700: "Aletheia_HEXACO_700",
}
BASE = ["Chow-Liu", "Autoencoder", "Auto-RPR", "Mahalanobis pooled",
        "Constant first", "Straightlining"]
BIG_FIVE = ["RT", "IRV", "maxlongstring", "synonyms", "antonyms", "RPR", "mahal",
            "r_pbis", "lz", "Gnormed", "ht", "outfit", "infit", "INDCHI"]
HEXACO = ["Even-odd inconsistency", "RPR adapted", "Longest identical run",
          "Low raw variability", "High keyed variability", "Antonyms pooled at -0.20"]


def hexaco_precision(answers: pd.DataFrame, scores: pd.DataFrame) -> None:
    """Restore unrounded values where 15-digit CSV formatting changes ties.

    Use the same key and summation order as the replication's hex_measures
    (Schroeders et al., OSF mct37, script 06). Reversed items are negative.
    """
    domains = np.array([
        [6, -30, 54, -12, 36, -60, 18, -42, -24, -48],
        [5, 29, -53, 11, -35, 17, -41, 23, 47, -59],
        [4, -28, -52, -10, 34, 58, 16, 40, 22, -46],
        [3, 27, -9, 33, 51, -15, 39, -57, -21, 45],
        [2, -26, 8, -32, -14, 38, 50, -20, -44, -56],
        [-1, 25, 7, -31, 13, 37, -49, -19, 43, -55],
    ])
    raw = answers.to_numpy(float)
    items = raw[:, np.abs(domains) - 1]
    keyed = np.where(domains < 0, 6 - items, items)
    reverse = sorted(-domains[domains < 0])
    forward = sorted(domains[domains > 0])
    ordered = raw[:, np.array(reverse + forward) - 1].copy()
    ordered[:, :len(reverse)] = 6 - ordered[:, :len(reverse)]
    i, j = np.where(np.triu(np.corrcoef(ordered.T) < -0.20, 1))
    left, right = ordered[:, i], ordered[:, j]
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    norm = np.sqrt((left * left).sum(axis=1) * (right * right).sum(axis=1))
    corr = np.divide((left * right).sum(axis=1), norm,
                     out=np.full(len(raw), np.nan), where=norm > 1e-12)
    for name, values in {
        "Low raw variability": -raw.std(axis=1, ddof=1),
        "High keyed variability": keyed.reshape(len(raw), -1).std(axis=1, ddof=1),
        "Antonyms pooled at -0.20": corr,
    }.items():
        if not np.allclose(values, scores[name], equal_nan=True, atol=1e-12, rtol=1e-12):
            raise ValueError(f"HEXACO input or scoring key mismatch for {name}")
        scores[name] = values


def auc(labels: pd.Series, scores: pd.Series) -> float:
    """Probability a case outranks a control, counting equal scores as half."""
    cases = scores[labels.eq(1)].to_numpy()
    controls = scores[labels.eq(0)].to_numpy()
    if not len(cases) or not len(controls) or not np.isfinite(scores).all():
        raise ValueError("AUC requires both groups and finite scores")
    difference = cases[:, None] - controls[None, :]
    return float((difference > 0).mean() + 0.5 * (difference == 0).mean())


def aggregate(folder: Path, n: int) -> dict:
    answers = pd.read_csv(folder / "inputs" / f"{INPUTS[n]}.csv", index_col="response_id")
    table = pd.read_csv(folder / "results" / f"rankings_{n}.csv",
                        index_col="response_id", float_precision="round_trip")
    if (answers.shape != (n, 60) or len(table) != n or not table.index.is_unique
            or not answers.index.is_unique or not answers.index.isin(table.index).all()):
        raise ValueError(f"Expected matching IDs for {n} respondents and 60 answers")
    table = table.loc[answers.index].copy()
    labels = table["assigned_careless"]
    if not labels.isin([0, 1]).all():
        raise ValueError("Expected binary instruction assignments")
    _, signals = analyze_signals(answers)
    # Higher scores indicate greater suspicion in all input rankings.
    table["Auto-RPR"] = -signals["auto_rpr"]
    table["Straightlining"] = signals["straightlined"].astype(int)
    if not table["Straightlining"].eq(table["constant_all_60"]).all():
        raise ValueError(f"Straightlining mismatch in sample of {n}")
    if n in (481, 300):
        methods = BASE + BIG_FIVE + ["bogus" if n == 481 else "Ires"]
    else:
        hexaco_precision(answers, table)
        methods = BASE + HEXACO + ["Speed observed" if n == 700 else "Speed winsorized"]
    common = table[methods].notna().all(axis=1)
    scores = {}
    for method in methods:
        valid = table[method].notna()
        scores[method] = [
            round(auc(labels[valid], table.loc[valid, method]), 10),
            int(valid.sum()),
            round(auc(labels[common], table.loc[common, method]), 10),
        ]
    return {"cases": int(labels.sum()), "commonN": int(common.sum()),
            "commonCases": int(labels[common].sum()), "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replication", type=Path)
    folder = parser.parse_args().replication
    lines = [
        "// Generated by scripts/samples/build_experiment_benchmarks.py.",
        "// Key = sample size. Score tuple = [available AUC, available N, common AUC].",
        "export const experimentScores: Record<number, {",
        "  cases: number;",
        "  commonN: number;",
        "  commonCases: number;",
        "  scores: Record<string, [number, number, number]>;",
        "}> = {",
    ]
    for n in INPUTS:
        result = aggregate(folder, n)
        lines.append(f"  {n}: {{")
        for key in ("cases", "commonN", "commonCases"):
            lines.append(f"    {key}: {result[key]},")
        lines.append("    scores: {")
        for method, values in result["scores"].items():
            lines.append(f"      {json.dumps(method)}: {json.dumps(values, allow_nan=False)},")
        lines.extend(["    },", "  },"])
    lines.append("};")
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
