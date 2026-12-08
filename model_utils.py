"""
model_utils.py
--------------
Helper functions for the House Price Prediction app.

These functions do NOT use Streamlit, so they are easy to test on their own.
app.py imports them. The preprocessing here is exactly what data_analysis.py
does for training: one-hot encode "ocean_proximity" with pd.get_dummies and
keep the same column names/order the model was trained on.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Column-name prefix that pd.get_dummies creates for ocean_proximity
OCEAN_PREFIX = "ocean_proximity_"

# Values you gave me. They are only used if metrics.json is missing.
DEFAULT_METRICS = {
    "algorithm": "Linear Regression",
    "mae": 50670.74,
    "mse": 4908476721.16,
    "rmse": 70060.52,
    "r2": 0.6254,
}


def format_usd(value):
    """Format a number as US dollars, e.g. 196704.06 -> '$196,704.06'."""
    return f"${value:,.2f}"


def get_ocean_options(model):
    """
    Read the ocean-proximity categories from the model itself
    (so we never hardcode names that could differ from training).
    """
    return sorted(
        str(col)[len(OCEAN_PREFIX):]
        for col in model.feature_names_in_
        if str(col).startswith(OCEAN_PREFIX)
    )


def build_input_frame(model, values, ocean):
    """
    Turn the form values into a one-row DataFrame with EXACTLY the columns
    (and order) the model was trained on.

    values : dict like {"longitude": -122.23, ..., "median_income": 4.0}
    ocean  : the selected ocean_proximity text, e.g. "INLAND"
    """
    expected = list(model.feature_names_in_)

    # The chosen category must be one the model knows about
    if f"{OCEAN_PREFIX}{ocean}" not in expected:
        raise ValueError(f"Unknown ocean proximity category: '{ocean}'.")

    # Every numeric feature the model expects must be supplied by the form.
    # (Otherwise reindex(fill_value=0) would silently insert zeros.)
    needed_numeric = [c for c in expected if not c.startswith(OCEAN_PREFIX)]
    missing = [c for c in needed_numeric if c not in values]
    if missing:
        raise ValueError(f"The form is missing model features: {missing}")

    # Same steps as training: dataframe -> get_dummies -> match model columns
    row = {name: values[name] for name in needed_numeric}
    row["ocean_proximity"] = ocean
    frame = pd.DataFrame([row])
    frame = pd.get_dummies(frame, columns=["ocean_proximity"], dtype=int)
    frame = frame.reindex(columns=expected, fill_value=0)
    frame = frame.astype(float)

    # Final safety checks: no missing / infinite values
    if frame.isnull().any().any():
        raise ValueError("The input contains missing values.")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("The input contains invalid (infinite) values.")
    return frame


def predict_price(model, frame):
    """Return the predicted price as a plain Python float."""
    return float(model.predict(frame)[0])


def validate_inputs(values, data_ranges=None):
    """
    Check the form values.
    Returns (errors, warnings):
      errors   -> impossible inputs; prediction is blocked
      warnings -> unusual inputs; prediction still allowed
    data_ranges : optional dict {feature: (min, max)} from the training data
    """
    errors, warnings = [], []

    for name, value in values.items():
        if value is None or not np.isfinite(value):
            errors.append(f"{name.replace('_', ' ').title()} must be a valid number.")
    if errors:
        return errors, warnings

    if values["total_bedrooms"] > values["total_rooms"]:
        errors.append("Total bedrooms cannot be greater than total rooms.")
    if values["households"] > values["population"]:
        warnings.append(
            "Households is greater than population, which is unusual. "
            "Please double-check these two values."
        )

    if data_ranges:
        for name, (low, high) in data_ranges.items():
            if name in values and not (low <= values[name] <= high):
                warnings.append(
                    f"{name.replace('_', ' ').title()} = {values[name]:,} is outside the "
                    f"range seen in the data ({low:,.2f} to {high:,.2f}), so the "
                    f"estimate may be unreliable."
                )
    return errors, warnings


def load_metrics(path):
    """
    Load metrics.json if it exists and is valid; otherwise use DEFAULT_METRICS.
    Returns (metrics_dict, source_text).
    """
    path = Path(path)
    if path.exists():
        try:
            with open(path) as f:
                data = json.load(f)
            if all(k in data for k in ("mae", "mse", "rmse", "r2")):
                data.setdefault("algorithm", "Linear Regression")
                return data, "metrics.json (saved by data_analysis.py)"
        except (json.JSONDecodeError, OSError):
            pass
    return dict(DEFAULT_METRICS), "values you provided (metrics.json not found)"
