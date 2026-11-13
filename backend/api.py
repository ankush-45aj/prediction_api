"""HTTP API for the agriculture prediction models."""

from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.model_registry import find_model, model_directory
from backend.price_prediction import predict_fair_price, validate_price_bundle
from backend.task_catalog import TASKS, TASK_BY_KEY
from backend.chatbot import chat_response
from market_demand import (
    build_model_history,
    build_monthly_demand,
    predict_next_month,
    prepare_orders,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUYER_PACKAGE_DIR = PROJECT_ROOT / "task_buyer_matching" / "task_6_buyer_matching"
BUYER_DATA_DIR = BUYER_PACKAGE_DIR / "data"
BUYER_DATABASE = BUYER_DATA_DIR / "Agriculture_Relational.sqlite"

TASK_ROUTES = {
    "market_demand_prediction": "/api/v1/market-demand-prediction",
    "intelligent_price_prediction": "/api/v1/intelligent-price-prediction",
    "seasonal_price_analysis": "/api/v1/seasonal-price-analysis",
    "smart_field_monitoring": "/api/v1/smart-field-monitoring",
    "smart_irrigation_fertigation": "/api/v1/smart-irrigation-fertigation",
    "ai_buyer_recommendation": "/api/v1/ai-buyer-recommendation",
    "smart_crop_distribution_transparency": (
        "/api/v1/smart-crop-distribution-transparency"
    ),
}

app = FastAPI(
    title="Agriculture Prediction API",
    description=(
        "Prediction and buyer-recommendation endpoints for the agriculture "
        "project. Request and response schemas are available at /docs."
    ),
    version="1.0.0",
)
cors_origins = [
    origin.strip()
    for origin in os.environ.get("AGRI_API_CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class DemandRequest(BaseModel):
    orders: list[dict[str, Any]] = Field(
        description="Historical Buyer_Orders rows used to build lag features."
    )


class FairPriceRequest(BaseModel):
    crop_name: str
    district: str
    cost_per_unit: float = Field(ge=0)
    order_quantity: float = Field(gt=0)
    unit: str
    expected_selling_price: float | None = Field(default=None, ge=0)
    prediction_date: date | None = None


class SeasonalPriceRequest(FairPriceRequest):
    year: int | None = Field(default=None, ge=2000, le=2200)


class FeaturePredictionRequest(BaseModel):
    features: dict[str, str | int | float] = Field(
        description="Values keyed by the model's exact feature names."
    )


class BuyerRecommendationRequest(BaseModel):
    lot_id: str | None = None
    crop_id: str | None = None
    crop_name: str = "Tomato"
    grade: str = Field(default="A", pattern="^[ABCabc]$")
    quantity_kg: float = Field(default=5000, gt=0)
    expected_price_per_kg: float = Field(default=25, gt=0)
    district: str = "Nashik"
    state: str = "Maharashtra"
    top_k: int = Field(default=5, ge=1, le=50)


class CropForecastRequest(BaseModel):
    crop_name: str
    district: str
    grade: str = Field(default="B", pattern="^[ABCabc]$")
    delivery_zone: str | None = None
    buyer_type: str | None = None
    delivery_date: date = Field(default_factory=date.today)


class ChatRequest(BaseModel):
    command: str = Field(min_length=1, max_length=2000)
    context: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional structured data for the selected tool. Use `orders` for "
            "market demand or `features` for sensor/irrigation predictions."
        ),
    )


@lru_cache(maxsize=16)
def _load_artifact_cached(artifact_path: str, modified_ns: int) -> Any:
    del modified_ns
    return joblib.load(artifact_path)


def _get_artifact(task_key: str) -> Any:
    try:
        artifact_path = find_model(task_key)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if artifact_path is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"No model artifact is installed for {task_key}. Add one trusted "
                f".joblib, .pkl, or .pickle file to {model_directory(task_key)}."
            ),
        )
    try:
        return _load_artifact_cached(
            str(artifact_path), artifact_path.stat().st_mtime_ns
        )
    except (ImportError, OSError, EOFError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Could not load {artifact_path.name} for {task_key}: {exc}. "
                "Check the artifact's training/runtime dependency versions."
            ),
        ) from exc


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _dataframe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return _json_value(frame.to_dict(orient="records"))


def _model_and_feature_names(task_key: str, artifact: Any) -> tuple[Any, list[str]]:
    if isinstance(artifact, dict):
        model = artifact.get("model", artifact.get("pipeline"))
        declared_names = artifact.get("feature_columns")
    else:
        model = artifact
        declared_names = None
    if model is None or not callable(getattr(model, "predict", None)):
        raise HTTPException(
            status_code=503,
            detail=f"The {task_key} artifact does not contain a predict-capable model.",
        )

    fitted_names = getattr(model, "feature_names_in_", None)
    if fitted_names is not None:
        names = [str(name) for name in fitted_names]
    elif declared_names is not None:
        names = [str(name) for name in declared_names]
    else:
        names = [feature.name for feature in TASK_BY_KEY[task_key].model_features]
    if len(names) != len(set(names)):
        raise HTTPException(
            status_code=503,
            detail=f"The {task_key} model reports duplicate input feature names.",
        )
    expected_count = getattr(model, "n_features_in_", None)
    if expected_count is not None and int(expected_count) != len(names):
        raise HTTPException(
            status_code=503,
            detail=(
                f"The {task_key} model expects {expected_count} features, but "
                f"its configured input schema has {len(names)}."
            ),
        )
    return model, names


def _predict_feature_model(task_key: str, values: dict[str, Any]) -> dict[str, Any]:
    artifact = _get_artifact(task_key)
    model, feature_names = _model_and_feature_names(task_key, artifact)
    missing = [name for name in feature_names if name not in values]
    unexpected = [name for name in values if name not in feature_names]
    if missing or unexpected:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input features must match the model feature names.",
                "missing_features": missing,
                "unexpected_features": unexpected,
                "required_features": feature_names,
            },
        )

    input_frame = pd.DataFrame(
        [{name: values[name] for name in feature_names}], columns=feature_names
    )
    try:
        prediction = model.predict(input_frame)[0]
        result: dict[str, Any] = {"prediction": _json_value(prediction)}
        predict_proba = getattr(model, "predict_proba", None)
        if callable(predict_proba):
            probabilities = predict_proba(input_frame)[0]
            classes = getattr(model, "classes_", range(len(probabilities)))
            result["probabilities"] = {
                str(_json_value(label)): float(probability)
                for label, probability in zip(classes, probabilities)
            }
        return result
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"The model rejected these feature values: {exc}",
        ) from exc


def _validated_price_bundle() -> dict[str, Any]:
    artifact = _get_artifact("intelligent_price_prediction")
    try:
        return validate_price_bundle(artifact)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"The fair-price model bundle is invalid: {exc}",
        ) from exc


def _forecast_from_bundle(
    bundle: dict[str, Any],
    crop_name: str,
    district: str,
    grade: str,
    delivery_zone: str | None,
    buyer_type: str | None,
    delivery_date: date,
) -> dict[str, Any]:
    required_keys = {
        "demand_model",
        "price_model",
        "encoder",
        "cat_cols",
        "num_cols",
        "metadata",
    }
    missing_keys = required_keys.difference(bundle)
    if missing_keys:
        raise HTTPException(
            status_code=503,
            detail=f"The forecast bundle is missing keys: {sorted(missing_keys)}.",
        )

    metadata = bundle["metadata"]
    crop_catalog = metadata.get("crops", {})
    crop_info = crop_catalog.get(crop_name, {})
    base_price = float(crop_info.get("Indicative_Base_Price_INR", 30.0))
    shelf_life = float(crop_info.get("Typical_Shelf_Life_Days", 7.0))
    zone = delivery_zone or metadata.get("district_zone_map", {}).get(
        district, "Southern"
    )
    resolved_buyer_type = buyer_type or (
        "Wholesaler"
        if "Wholesaler" in metadata.get("buyer_types", [])
        else metadata.get("buyer_types", ["Wholesaler"])[0]
    )
    category_values = {
        "Crop_Name": crop_name,
        "Crop_Category": crop_info.get("Crop_Category", "Vegetable"),
        "Grade": grade.upper(),
        "District": district,
        "Delivery_Zone": zone,
        "Buyer_Type": resolved_buyer_type,
    }
    numeric_values = {
        "Indicative_Base_Price_INR": base_price,
        "Typical_Shelf_Life_Days": shelf_life,
        "Month": delivery_date.month,
        "DayOfWeek": delivery_date.weekday(),
        "DayOfMonth": delivery_date.day,
        "Quarter": (delivery_date.month - 1) // 3 + 1,
    }

    try:
        categorical = pd.DataFrame(
            [{name: category_values[name] for name in bundle["cat_cols"]}],
            columns=bundle["cat_cols"],
        )
        numerical = pd.DataFrame(
            [{name: numeric_values[name] for name in bundle["num_cols"]}],
            columns=bundle["num_cols"],
        )
        encoded = bundle["encoder"].transform(categorical)
        model_input = np.hstack([encoded, numerical.to_numpy()])
        predicted_demand = max(
            1.0, float(bundle["demand_model"].predict(model_input)[0])
        )
        predicted_price = max(
            1.0, float(bundle["price_model"].predict(model_input)[0])
        )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"The forecast model rejected the supplied scenario: {exc}",
        ) from exc

    return {
        "crop_name": crop_name,
        "crop_category": category_values["Crop_Category"],
        "grade": grade.upper(),
        "district": district,
        "delivery_zone": zone,
        "buyer_type": resolved_buyer_type,
        "delivery_date": delivery_date.isoformat(),
        "indicative_base_price_inr_per_kg": base_price,
        "predicted_demand_kg": round(predicted_demand, 2),
        "predicted_price_inr_per_kg": round(predicted_price, 2),
        "total_lot_value_inr": round(predicted_demand * predicted_price, 2),
        "price_variance_percent": (
            round((predicted_price - base_price) / base_price * 100, 1)
            if base_price > 0
            else None
        ),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    available: dict[str, str | None] = {}
    model_errors: dict[str, str] = {}
    for task in TASKS:
        try:
            artifact = find_model(task.key)
            available[task.key] = artifact.name if artifact is not None else None
            if artifact is None:
                if task.key != "seasonal_price_analysis":
                    model_errors[task.key] = "No model artifact is installed."
            else:
                _get_artifact(task.key)
        except (ValueError, HTTPException) as exc:
            model_errors[task.key] = str(exc.detail) if isinstance(
                exc, HTTPException
            ) else str(exc)
    return {
        "status": "degraded" if model_errors else "ok",
        "models": available,
        "model_errors": model_errors,
    }


@app.get("/api/v1/tasks")
def list_tasks() -> list[dict[str, Any]]:
    result = []
    for task in TASKS:
        try:
            artifact = find_model(task.key)
        except ValueError as exc:
            result.append(
                {
                    "key": task.key,
                    "name": task.title,
                    "route": TASK_ROUTES[task.key],
                    "method": "POST",
                    "model_file": None,
                    "model_error": str(exc),
                }
            )
            continue
        result.append({
            "key": task.key,
            "name": task.title,
            "route": TASK_ROUTES[task.key],
            "method": "POST",
            "model_file": artifact.name if artifact is not None else None,
        })
    return result


@app.get("/api/v1/tasks/{task_key}/schema")
def task_schema(task_key: str) -> dict[str, Any]:
    task = TASK_BY_KEY.get(task_key)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Unknown task: {task_key}")
    if task_key in {
        "market_demand_prediction",
        "intelligent_price_prediction",
        "seasonal_price_analysis",
        "ai_buyer_recommendation",
        "smart_crop_distribution_transparency",
    }:
        return {
            "task": task_key,
            "route": TASK_ROUTES[task_key],
            "features": [
                {"name": feature.name, "kind": feature.kind}
                for feature in task.model_features
            ],
        }
    artifact = _get_artifact(task_key)
    _, feature_names = _model_and_feature_names(task_key, artifact)
    return {
        "task": task_key,
        "route": TASK_ROUTES[task_key],
        "features": [{"name": name} for name in feature_names],
    }


@app.post("/api/v1/market-demand-prediction")
def market_demand_prediction(request: DemandRequest) -> dict[str, Any]:
    if not request.orders:
        raise HTTPException(status_code=422, detail="Provide at least one order row.")
    try:
        orders, _ = prepare_orders(pd.DataFrame(request.orders))
        monthly = build_monthly_demand(orders)
        history = build_model_history(monthly)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    model = _get_artifact("market_demand_prediction")
    try:
        predictions = predict_next_month(history, model, "Saved project model")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    overall = (
        predictions.groupby(
            ["Year_Month", "Crop_Name", "Selected_Model"], as_index=False
        )["Predicted_Monthly_Demand_kg"]
        .sum()
        .sort_values("Predicted_Monthly_Demand_kg", ascending=False)
        .reset_index(drop=True)
    )
    overall["Rank"] = overall["Predicted_Monthly_Demand_kg"].rank(
        method="dense", ascending=False
    ).astype(int)
    return _json_value(
        {
            "forecast_month": predictions["Year_Month"].iloc[0].strftime("%B %Y"),
            "history_months": int(monthly["Year_Month"].nunique()),
            "order_count": int(orders["Order_ID"].nunique()),
            "cancelled_order_count": int(orders["Is_Cancelled"].sum()),
            "predictions": _dataframe_records(predictions),
            "overall_crop_ranking": _dataframe_records(overall),
            "notice": (
                "Forecast quality depends on the submitted historical data and "
                "the supplied model."
            ),
        }
    )


@app.post("/api/v1/intelligent-price-prediction")
def intelligent_price_prediction(request: FairPriceRequest) -> dict[str, Any]:
    bundle = _validated_price_bundle()
    try:
        result = predict_fair_price(
            bundle=bundle,
            crop_name=request.crop_name,
            district=request.district,
            cost_per_unit=request.cost_per_unit,
            order_quantity=request.order_quantity,
            unit=request.unit,
            expected_selling_price=request.expected_selling_price,
            prediction_date=request.prediction_date,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@app.post("/api/v1/seasonal-price-analysis")
def seasonal_price_analysis(request: SeasonalPriceRequest) -> dict[str, Any]:
    bundle = _validated_price_bundle()
    year = request.year or (request.prediction_date.year if request.prediction_date else date.today().year)
    monthly_estimates = []
    try:
        for month in range(1, 13):
            result = predict_fair_price(
                bundle=bundle,
                crop_name=request.crop_name,
                district=request.district,
                cost_per_unit=request.cost_per_unit,
                order_quantity=request.order_quantity,
                unit=request.unit,
                expected_selling_price=request.expected_selling_price,
                prediction_date=date(year, month, 15),
            )
            monthly_estimates.append(
                {
                    "month": month,
                    "month_name": date(year, month, 1).strftime("%B"),
                    "predicted_fair_price": result["predicted_fair_price"],
                    "unit": result["unit"],
                    "currency": result["currency"],
                }
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "crop_name": request.crop_name,
        "district": request.district,
        "year": year,
        "source": "intelligent_price_prediction model (month-varying input)",
        "monthly_estimates": monthly_estimates,
        "highest_price_month": max(
            monthly_estimates, key=lambda row: row["predicted_fair_price"]
        )["month_name"],
        "lowest_price_month": min(
            monthly_estimates, key=lambda row: row["predicted_fair_price"]
        )["month_name"],
        "notice": (
            "No dedicated seasonal model is installed; estimates reuse the "
            "fair-price model with each calendar month as input."
        ),
    }


@app.post("/api/v1/smart-field-monitoring")
def smart_field_monitoring(request: FeaturePredictionRequest) -> dict[str, Any]:
    return _predict_feature_model("smart_field_monitoring", request.features)


@app.post("/api/v1/smart-irrigation-fertigation")
def smart_irrigation_fertigation(
    request: FeaturePredictionRequest,
) -> dict[str, Any]:
    result = _predict_feature_model("smart_irrigation_fertigation", request.features)
    result["notice"] = (
        "The supplied training script derives the target from an example "
        "moisture threshold; this model output is not agronomic advice."
    )
    return result


@app.post("/api/v1/ai-buyer-recommendation")
def ai_buyer_recommendation(
    request: BuyerRecommendationRequest,
) -> dict[str, Any]:
    model_path = _get_model_path("ai_buyer_recommendation")
    try:
        from task_buyer_matching.task_6_buyer_matching.src.recommend_buyers import (
            get_lot_details,
            recommend_top_buyers,
        )

        if request.lot_id:
            lot = get_lot_details(
                request.lot_id,
                db_path=str(BUYER_DATABASE),
                data_dir=str(BUYER_DATA_DIR),
            )
            recommendations = recommend_top_buyers(
                lot_dict=lot,
                top_k=request.top_k,
                data_dir=str(BUYER_DATA_DIR),
                db_path=str(BUYER_DATABASE),
                model_path=str(model_path),
            )
        else:
            lot = {
                "Lot_ID": "CUSTOM_SIMULATION_LOT",
                "Crop_ID": request.crop_id or "C101",
                "Crop_Name": request.crop_name,
                "Grade": request.grade.upper(),
                "Quantity_KG": request.quantity_kg,
                "Expected_Price_Per_KG": request.expected_price_per_kg,
                "District": request.district,
                "State": request.state,
                "Typical_Shelf_Life_Days": 14,
                "Indicative_Base_Price_Per_KG": request.expected_price_per_kg,
            }
            recommendations = recommend_top_buyers(
                lot_dict=lot,
                top_k=request.top_k,
                data_dir=str(BUYER_DATA_DIR),
                db_path=str(BUYER_DATABASE),
                model_path=str(model_path),
            )
    except (ImportError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Buyer recommendation dependencies or data are unavailable: {exc}",
        ) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "lot_info": _json_value(lot),
        "returned_matches": len(recommendations),
        "matches": _dataframe_records(recommendations),
    }


def _get_model_path(task_key: str) -> Path:
    try:
        model_path = find_model(task_key)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if model_path is None:
        raise HTTPException(
            status_code=503,
            detail=f"No model artifact is installed for {task_key}.",
        )
    return model_path


@app.post("/api/v1/smart-crop-distribution-transparency")
def smart_crop_distribution_transparency(
    request: CropForecastRequest,
) -> dict[str, Any]:
    bundle = _get_artifact("smart_crop_distribution_transparency")
    if not isinstance(bundle, dict):
        raise HTTPException(
            status_code=503,
            detail="The crop forecast artifact must be a model bundle dictionary.",
        )
    result = _forecast_from_bundle(
        bundle=bundle,
        crop_name=request.crop_name,
        district=request.district,
        grade=request.grade,
        delivery_zone=request.delivery_zone,
        buyer_type=request.buyer_type,
        delivery_date=request.delivery_date,
    )
    result["model_metrics"] = _json_value(bundle.get("metrics", {}))
    result["notice"] = (
        "This installed artifact forecasts order demand and clearing price; "
        "it does not classify crop distribution or transparency."
    )
    return result


def _execute_chat_tool(task_key: str, values: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a chat request to the same implementation as its API route."""
    if task_key == "market_demand_prediction":
        return market_demand_prediction(DemandRequest(**values))
    if task_key == "intelligent_price_prediction":
        return intelligent_price_prediction(FairPriceRequest(**values))
    if task_key == "seasonal_price_analysis":
        return seasonal_price_analysis(SeasonalPriceRequest(**values))
    if task_key == "smart_field_monitoring":
        return smart_field_monitoring(FeaturePredictionRequest(**values))
    if task_key == "smart_irrigation_fertigation":
        return smart_irrigation_fertigation(FeaturePredictionRequest(**values))
    if task_key == "ai_buyer_recommendation":
        return ai_buyer_recommendation(BuyerRecommendationRequest(**values))
    if task_key == "smart_crop_distribution_transparency":
        return smart_crop_distribution_transparency(CropForecastRequest(**values))
    raise HTTPException(status_code=500, detail=f"No chat dispatcher for {task_key}.")


@app.post("/api/v1/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    """Convert a natural-language command into a safe, validated model invocation."""
    return chat_response(request.command, _execute_chat_tool, request.context)
