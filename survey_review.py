"""Attach independent survey checks without changing model inputs or ranks."""

import numpy as np
import pandas as pd

from survey_signals import analyze_signals


def build_review(df, columns, response_time_column=None):
    """Use raw survey answers. Optional total durations are in seconds."""
    summary, rows = analyze_signals(df[columns])
    if response_time_column is not None:
        seconds = pd.to_numeric(df[response_time_column], errors="coerce").astype(float)
        seconds = seconds.where(np.isfinite(seconds) & (seconds > 0))
        valid = int(seconds.count())
        rows["response_seconds"] = seconds
        rows["time_percentile"] = 100 * (seconds.rank(method="average") - 0.5) / max(1, valid)
        summary["timing"] = {
            "column": response_time_column,
            "valid_rows": valid,
            "median_seconds": float(seconds.median()) if valid else None,
            "message": (
                "Lower percentiles indicate faster completion. Only finite, positive "
                "durations count. Check the context before excluding a response."
                if valid else "No valid durations. Supply positive numeric seconds."
            ),
        }
    return summary, rows


def review_row(rows, position):
    """Convert pandas and NumPy values into Firestore-safe primitives."""
    return {key: None if pd.isna(value) else value
            for key, value in rows.iloc[position].to_dict().items()}
