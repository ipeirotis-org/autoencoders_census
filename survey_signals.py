"""Optional diagnostics on *raw* retained answers, independent of model ranks.

Dependency uses categorical answers. Automatic resampled personal reliability
(Auto-RPR) makes stronger assumptions. It infers scales and item directions
from numeric ratings, so it cannot replace the questionnaire's scoring key.
Missing values are never treated as answers here.
"""

import numpy as np
import pandas as pd


_MIN_ROWS = 100
_MAX_ROWS = 4096
_MAX_ITEMS = 96
_MIN_STRAIGHT = 10
_SPLITS = 32


def _rating_scale(levels):
    """Only consider consecutive integer ratings with a usual 0 or 1 origin."""
    if len(levels) < 3:
        return None
    try:
        values = sorted(float(x) for x in levels)
    except (TypeError, ValueError, OverflowError):
        return None
    if values[0] not in (0, 1) or values != list(range(int(values[0]), int(values[0]) + len(values))):
        return None
    return int(values[0]), int(values[-1])


def _screen(frame):
    """Scan once for complete constant patterns across all eligible columns."""
    eligible = {}
    same = np.zeros(len(frame), dtype=bool)
    for i in range(frame.shape[1]):
        codes, levels = pd.factorize(frame.iloc[:, i])
        if not 2 <= len(levels) <= 9:
            continue
        scale = _rating_scale(levels)
        # CSV readers can render the same rating as "1" or "1.0" depending
        # on whether a column had blanks. Normalize rating codes only.
        labels = pd.Index([float(x) for x in levels]) if scale else pd.Index(levels)
        if not eligible:
            first, first_levels = codes, labels
            same = codes >= 0
        elif same.any():
            # Compare actual labels, not each column's arbitrary factor codes.
            lookup = first_levels.get_indexer(labels)
            same &= (codes >= 0) & (lookup[codes] == first)
        eligible[i] = scale
    if len(eligible) < _MIN_STRAIGHT:
        same[:] = False
    return eligible, same


def _association(left, right):
    """Bias-corrected Cramér's V². Keep negative estimates until pooling.

    Codes run from 1 to 9, with missing values in row and column zero.
    The correction subtracts the finite-sample null expectation of phi².
    """
    counts = np.bincount(10 * left + right, minlength=100).reshape(10, 10)[1:, 1:]
    a, b = counts.sum(axis=1), counts.sum(axis=0)
    n, r, c = a.sum(), np.count_nonzero(a), np.count_nonzero(b)
    if n < max(40, r * c) or (a >= 5).sum() < 2 or (b >= 5).sum() < 2:
        return np.nan
    margins = np.outer(a, b)
    phi2 = (counts**2 / np.maximum(margins, 1)).sum() - 1
    df = min(r, c) - 1
    return (phi2 - (r - 1) * (c - 1) / (n - 1)) / (df - df**2 / (n - 1))


def _dependency(sample):
    """Select a partner on one half, measure it on the other, then swap.

    Even independent items can have a large maximum association on small
    surveys. Holding out respondents for measurement limits selection bias.
    The level cutoffs are descriptive heuristics, not accuracy estimates.
    """
    n, p = sample.shape
    result = dict(level="limited", score=None, rows_used=n, columns_used=p,
                  message="Too little data to assess patterns. Use at least 100 rows and two questions.")
    if n < _MIN_ROWS or p < 2:
        return result
    encoded = np.array([pd.factorize(sample.iloc[:, i])[0] + 1 for i in range(p)])
    estimates = np.full((2, p, p), np.nan)
    for matrix, half in zip(estimates, np.array_split(encoded, 2, axis=1)):
        for i in range(p):
            for j in range(i):
                matrix[i, j] = matrix[j, i] = _association(half[i], half[j])
    held_out = []
    for train, test in (estimates, estimates[::-1]):
        best = np.where(np.isfinite(train), train, -np.inf).argmax(axis=1)
        valid = np.isfinite(train).any(axis=1)
        held_out.extend(test[np.arange(p)[valid], best[valid]])
    supported = [v for v in held_out if np.isfinite(v)]
    if len(supported) < p:
        result["message"] = "Too few questions have enough overlapping, varied answers to assess patterns."
        return result
    score = float(np.sqrt(np.clip(np.mean(supported), 0, 1)))
    if score < 0.10:
        level, message = "weak", "Answers show little repeatable association. Treat rankings with extra caution."
    elif score < 0.30:
        level, message = "moderate", "Some questions predict one another. Check unusual answers in context."
    else:
        level, message = "strong", "Related answers form clear patterns. Unusual combinations can still be genuine."
    return dict(result, level=level, message=message, score=score)


def _groups(ratings):
    """Average-linkage clustering of absolute correlations, then infer signs."""
    corr = ratings.corr(min_periods=max(60, len(ratings) // 2)).fillna(0).to_numpy()
    similarity = np.abs(corr)
    np.fill_diagonal(similarity, 0)
    groups = [[i] for i in range(len(corr))]
    cutoff = max(0.28, 3 / np.sqrt(len(ratings)))
    while similarity.max() >= cutoff:
        i, j = np.unravel_index(similarity.argmax(), similarity.shape)
        a, b = len(groups[i]), len(groups[j])
        merged = (a * similarity[i] + b * similarity[j]) / (a + b)
        similarity[i, :] = similarity[:, i] = merged
        similarity[i, i] = 0
        similarity[j, :] = similarity[:, j] = 0
        groups[i].extend(groups[j])
        groups[j] = []
    for members in groups:
        if len(members) < 4:
            continue
        block = corr[np.ix_(members, members)]
        anchor = np.abs(block).sum(axis=1).argmax()
        signs = np.where(block[anchor] < 0, -1, 1)
        if signs.sum() < 0:
            signs *= -1
        # Reject clusters where the inferred key leaves contradictory items.
        keyed = block * np.outer(signs, signs)
        np.fill_diagonal(keyed, 0)
        if (keyed.sum(axis=1) / (len(members) - 1)).min() >= 0.12:
            yield members, signs


def _split_scores(values, groups):
    """Correlate each person's profiles across groups for repeated splits."""
    rng = np.random.default_rng(42)
    halves = np.empty((2, len(values), _SPLITS, len(groups)))
    for j, (members, signs) in enumerate(groups):
        block = values[:, members] * signs
        size = len(members) // 2
        # For odd-sized groups a different item can sit out each split.
        order = np.array([rng.permutation(len(members)) for _ in range(_SPLITS)])
        observed = np.isfinite(block).astype(float)
        filled = np.nan_to_num(block)
        for side in range(2):
            mask = np.zeros((len(members), _SPLITS))
            mask[order[:, side * size:(side + 1) * size].T, np.arange(_SPLITS)] = 1
            count = observed @ mask
            halves[side, :, :, j] = (filled @ mask) / np.where(count >= size / 2, count, np.nan)
    # Require paired halves for every group and meaningful between-group variation.
    halves -= halves.mean(axis=-1, keepdims=True)
    left, right = halves
    denom = np.sqrt((left**2).sum(axis=-1) * (right**2).sum(axis=-1))
    valid = denom > 0
    corr = np.zeros_like(denom)
    np.divide((left * right).sum(axis=-1), denom, out=corr, where=valid)
    n = valid.sum(axis=1)
    mean = corr.sum(axis=1) / np.where(n >= _SPLITS // 2, n, np.nan)
    # Spearman–Brown correction for full-length scales, bounded for negative r.
    return np.clip(2 * mean / np.maximum(1 + mean, 1e-12), -1, 1)


def _auto_rpr(frame, sample, eligible, scores):
    status = dict(available=False, groups=0, items=0, resamples=0, scored_rows=0,
                  message="Needs 100 respondents and at least 12 questions on a common numeric rating scale.")
    if len(sample) < _MIN_ROWS:
        return status
    scales = {}
    for col in sample.columns:
        if eligible[col] is not None and sample[col].count() >= 0.8 * len(sample):
            scales.setdefault(eligible[col], []).append(col)
    if not scales:
        return status
    scale = max(scales, key=lambda s: len(scales[s]))
    columns = scales[scale]
    if len(columns) < 12:
        return status
    ratings = sample[columns].apply(pd.to_numeric, errors="coerce")
    groups = list(_groups(ratings))
    used = [m for members, _ in groups for m in members]
    status.update(groups=len(groups), items=len(used))
    if len(groups) < 3:
        return dict(status, message="Could not infer three consistent groups of at least four questions each.")
    for start in range(0, len(frame), 2048):
        block = frame.iloc[start:start + 2048, columns].apply(pd.to_numeric, errors="coerce")
        values = block.to_numpy(dtype=float, na_value=np.nan)
        observed = values[:, used]
        supported = np.isfinite(observed).sum(axis=1) >= 0.8 * len(used)
        # A flat response can look variable after reverse keying.
        low = np.fmin.reduce(observed, axis=1)
        high = np.fmax.reduce(observed, axis=1)
        supported &= low < high
        if supported.any():
            scores[start:start + len(block)][supported] = _split_scores(
                values[supported] - sum(scale) / 2, groups
            )
    scored = int(np.isfinite(scores).sum())
    message = ("Experimental. Lower scores mean less agreement across split halves. "
               "Inferred groups, rating order and reverse scoring may be wrong.")
    if not scored:
        message = "Too few complete or varied answers to compare split halves."
    return dict(status, available=bool(scored), resamples=_SPLITS, scored_rows=scored, message=message)


def analyze_signals(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Return a JSON-safe summary and row diagnostics in original input order.

    Infer structure on a bounded, reproducible sample. Check all rows for
    straightlining and score all supported rows. Never modify model inputs.
    """
    eligible, straight = _screen(frame)
    rng = np.random.default_rng(1234)
    rows = rng.choice(len(frame), min(_MAX_ROWS, len(frame)), replace=False)
    cols = list(eligible)
    if len(cols) > _MAX_ITEMS:
        cols = sorted(rng.choice(cols, _MAX_ITEMS, replace=False).tolist())
    sample = frame.iloc[rows, cols].copy()
    sample.columns = cols
    scores = np.full(len(frame), np.nan)
    available = len(eligible) >= _MIN_STRAIGHT
    summary = {
        "dependency": _dependency(sample),
        "auto_rpr": _auto_rpr(frame, sample, eligible, scores),
        "straightlining": {
            "available": available,
            "items": len(eligible),
            "flagged_rows": int(straight.sum()),
            "message": ("Same answer on every retained question, with no blanks. Check whether this is plausible."
                        if available else "Needs at least 10 retained questions."),
        },
    }
    return summary, pd.DataFrame({"straightlined": straight, "auto_rpr": scores}, index=frame.index)
