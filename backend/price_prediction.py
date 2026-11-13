"""Fair-price prediction using the team's bundled price model and statistics."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


PRICE_FEATURES = (
    "crop_name",
    "district",
    "cost_per_kg",
    "expected_price_per_kg",
    "order_quantity_kg",
    "month",
    "year",
    "historical_avg_price_per_kg",
    "previous_global_avg_price",
)


def validate_price_bundle(bundle: Any) -> dict[str, Any]:
    if not isinstance(bundle, dict):
        raise TypeError("The fair-price artifact must be a bundle dictionary.")
    required = {
        "model",
        "history_stats",
        "global_average_price",
        "unit_factors",
    }
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Fair-price bundle is missing keys: {sorted(missing)}")
    if not callable(getattr(bundle["model"], "predict", None)):
        raise TypeError("The fair-price bundle's `model` must provide predict().")
    if not isinstance(bundle["history_stats"], dict):
        raise TypeError("Fair-price `history_stats` must be a dictionary.")
    if not isinstance(bundle["unit_factors"], dict) or not bundle["unit_factors"]:
        raise TypeError("Fair-price `unit_factors` must be a non-empty dictionary.")

    model_features = getattr(bundle["model"], "feature_names_in_", None)
    if model_features is not None and tuple(model_features) != PRICE_FEATURES:
        raise ValueError(
            "The fair-price model feature names do not match the supplied "
            f"predict.py schema. Expected {list(PRICE_FEATURES)}."
        )
    model_feature_count = getattr(bundle["model"], "n_features_in_", None)
    if model_feature_count is not None and int(model_feature_count) != len(PRICE_FEATURES):
        raise ValueError(
            f"The fair-price model expects {model_feature_count} features, but "
            f"predict.py provides {len(PRICE_FEATURES)}."
        )

    global_average = _finite_number(
        bundle["global_average_price"], "global_average_price"
    )
    if global_average < 0:
        raise ValueError("The bundle's global average price cannot be negative.")
    return bundle


def _finite_number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _normalize_crop_or_district(value: str, label: str) -> str:
    normalized = " ".join(str(value).strip().split()).title()
    if not normalized:
        raise ValueError(f"{label} cannot be empty.")
    return normalized


def predict_fair_price(
    bundle: dict[str, Any],
    crop_name: str,
    district: str,
    cost_per_unit: float,
    order_quantity: float,
    unit: str,
    expected_selling_price: float | None = None,
    prediction_date: str | date | datetime | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Predict fair unit price and estimated margin from the supplied model bundle."""
    bundle = validate_price_bundle(bundle)
    crop_name = _normalize_crop_or_district(crop_name, "Crop name")
    district = _normalize_crop_or_district(district, "District")

    unit_key = " ".join(str(unit).strip().casefold().split())
    normalized_factors = {
        " ".join(str(name).strip().casefold().split()): _finite_number(
            factor, f"unit factor for {name}"
        )
        for name, factor in bundle["unit_factors"].items()
    }
    if unit_key not in normalized_factors:
        supported_units = ", ".join(sorted(normalized_factors))
        raise ValueError(f"Unsupported unit. Use one of: {supported_units}.")
    factor = normalized_factors[unit_key]
    if factor <= 0:
        raise ValueError(f"Unit conversion factor for {unit_key} must be positive.")

    cost_per_unit = _finite_number(cost_per_unit, "Production cost")
    order_quantity = _finite_number(order_quantity, "Order quantity")
    if cost_per_unit < 0:
        raise ValueError("Production cost cannot be negative.")
    if order_quantity <= 0:
        raise ValueError("Order quantity must be greater than zero.")
    if expected_selling_price is None:
        expected_price_per_kg = np.nan
    else:
        expected_selling_price = _finite_number(
            expected_selling_price, "Expected selling price"
        )
        if expected_selling_price < 0:
            raise ValueError("Expected selling price cannot be negative.")
        expected_price_per_kg = expected_selling_price / factor

    history_stats = bundle["history_stats"]
    global_average = _finite_number(bundle["global_average_price"], "global average price")
    history_key = (crop_name, district)
    history_source = "crop_district" if history_key in history_stats else "global_fallback"
    historical_average = _finite_number(
        history_stats.get(history_key, global_average),
        "historical average price",
    )
    if historical_average < 0:
        raise ValueError("Historical average price cannot be negative.")

    if prediction_date is None:
        resolved_date = pd.Timestamp.today().normalize()
    else:
        resolved_date = pd.to_datetime(prediction_date, errors="coerce")
        if pd.isna(resolved_date):
            raise ValueError("Prediction date must be a valid date.")
        resolved_date = pd.Timestamp(resolved_date)

    input_data = pd.DataFrame(
        [
            {
                "crop_name": crop_name,
                "district": district,
                "cost_per_kg": cost_per_unit / factor,
                "expected_price_per_kg": expected_price_per_kg,
                "order_quantity_kg": order_quantity * factor,
                "month": resolved_date.month,
                "year": resolved_date.year,
                "historical_avg_price_per_kg": historical_average,
                "previous_global_avg_price": global_average,
            }
        ],
        columns=PRICE_FEATURES,
    )

    predicted_price_per_kg = _finite_number(
        bundle["model"].predict(input_data)[0], "Predicted fair price per kg"
    )
    predicted_price_per_unit = predicted_price_per_kg * factor
    profit_per_unit = predicted_price_per_unit - cost_per_unit
    profit_margin = (
        profit_per_unit / predicted_price_per_unit * 100
        if predicted_price_per_unit > 0
        else None
    )
    warning = (
        "Predicted market price is below production cost. "
        "Selling at this price may result in a loss."
        if predicted_price_per_unit < cost_per_unit
        else "Predicted market price is above production cost."
    )

    return {
        "crop_name": crop_name,
        "district": district,
        "prediction_date": str(resolved_date.date()),
        "unit": unit_key,
        "currency": str(bundle.get("currency", "INR")),
        "historical_average_source": history_source,
        "predicted_fair_price": round(predicted_price_per_unit, 2),
        "historical_average_price": round(historical_average * factor, 2),
        "production_cost": round(cost_per_unit, 2),
        "estimated_profit_per_unit": round(profit_per_unit, 2),
        "estimated_profit_margin_percent": (
            round(profit_margin, 2) if profit_margin is not None else None
        ),
        "warning": warning,
    }
