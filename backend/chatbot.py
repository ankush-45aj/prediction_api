"""Retrieval-assisted command router for the agriculture prediction API.

This module deliberately does not load an LLM at API start-up.  A Render web
service is normally too small to host a useful local model beside seven
prediction models.  Instead, it retrieves the relevant API contract, extracts
safe values from a command, and invokes the corresponding *local* route.  An
OpenAI-compatible small-model endpoint can be configured later for richer
intent extraction without changing the public chat API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from backend.task_catalog import TASK_BY_KEY


@dataclass(frozen=True)
class ToolMatch:
    key: str
    score: int


TOOL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "market_demand_prediction": ("market demand", "demand ranking", "buyer orders"),
    "intelligent_price_prediction": ("fair price", "price prediction", "market price", "price"),
    "seasonal_price_analysis": ("seasonal", "month by month", "best month", "yearly price"),
    "smart_field_monitoring": ("field monitoring", "soil moisture", "soil ph", "sensor"),
    "smart_irrigation_fertigation": ("irrigation", "fertigation", "water schedule"),
    "ai_buyer_recommendation": ("buyer", "buyers", "recommend buyer", "sell to"),
    "smart_crop_distribution_transparency": (
        "demand and price", "demand price", "crop forecast", "clearing price", "distribution",
    ),
}
SUPPORTED_CROPS = (
    "Banana",
    "Beans",
    "Beetroot",
    "Bitter Gourd",
    "Bottle Gourd",
    "Brinjal",
    "Cabbage",
    "Carrot",
    "Cauliflower",
    "Coconut",
    "Cotton",
    "Cucumber",
    "Drumstick",
    "Grapes",
    "Green Chilli",
    "Green Peas",
    "Groundnut",
    "Guava",
    "Ladies Finger",
    "Lemon",
    "Maize",
    "Mango",
    "Onion",
    "Paddy",
    "Papaya",
    "Potato",
    "Pumpkin",
    "Red Chilli",
    "Ridge Gourd",
    "Snake Gourd",
    "Sugarcane",
    "Tapioca",
    "Tomato",
    "Turmeric",
    "Watermelon",
)


def _is_greeting(command: str) -> bool:
    """Recognise standalone greetings without stealing a real prediction request."""
    normalized = " ".join(command.casefold().strip().split())
    return bool(re.fullmatch(r"(?:hi+|hyy+|hello|hey|what'?s up|whats up|what up|how are you)(?: there)?[!.?]*", normalized))


def _service_list() -> list[str]:
    return [task.title for task in TASK_BY_KEY.values()]


def _crop_from_command(command: str) -> str | None:
    for crop in sorted(SUPPORTED_CROPS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(crop)}s?\b", command, flags=re.IGNORECASE):
            return crop
    return None


def _number(value: Any) -> str:
    """Format a numeric result for a human response without changing raw data."""
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)


def present_result(task_key: str, result: dict[str, Any]) -> dict[str, Any]:
    """Create a concise user-facing explanation while preserving the raw API result."""
    if task_key == "intelligent_price_prediction":
        price = _number(result.get("predicted_fair_price"))
        unit = result.get("unit", "unit")
        return {
            "title": "Fair price estimate",
            "summary": f"The estimated fair market price is INR {price} per {unit}.",
            "highlights": [
                f"Production cost: INR {_number(result.get('production_cost'))} per {unit}",
                f"Estimated margin: {_number(result.get('estimated_profit_margin_percent'))}%",
                str(result.get("warning", "")),
            ],
        }
    if task_key == "seasonal_price_analysis":
        return {
            "title": "Seasonal price analysis",
            "summary": (
                f"For {result.get('crop_name')} in {result.get('district')}, "
                f"the highest estimated-price month is {result.get('highest_price_month')} "
                f"and the lowest is {result.get('lowest_price_month')}."
            ),
            "highlights": ["The response includes estimates for all 12 months."],
        }
    if task_key == "smart_crop_distribution_transparency":
        return {
            "title": "Crop demand and price forecast",
            "summary": (
                f"Expected demand is {_number(result.get('predicted_demand_kg'))} kg, "
                f"with an estimated clearing price of INR "
                f"{_number(result.get('predicted_price_inr_per_kg'))} per kg."
            ),
            "highlights": [
                f"Estimated lot value: INR {_number(result.get('total_lot_value_inr'))}",
                f"Delivery zone: {result.get('delivery_zone')}",
            ],
        }
    if task_key == "ai_buyer_recommendation":
        return {
            "title": "Buyer recommendations",
            "summary": f"Found {result.get('returned_matches', 0)} buyer matches for this lot.",
            "highlights": ["Review the `matches` list below before contacting a buyer."],
        }
    if task_key == "market_demand_prediction":
        ranking = result.get("overall_crop_ranking", [])
        best_crop = ranking[0].get("Crop_Name") if ranking else None
        return {
            "title": "Market demand forecast",
            "summary": f"Forecast prepared for {result.get('forecast_month')}." + (f" The highest-ranked crop is {best_crop}." if best_crop else ""),
            "highlights": [
                f"Order history used: {result.get('order_count', 0)} orders across {result.get('history_months', 0)} months.",
            ],
        }
    if task_key == "smart_field_monitoring":
        return {
            "title": "Field monitoring result",
            "summary": f"The field-condition model classified this reading as: {result.get('prediction')}.",
            "highlights": ["Use this as a model signal alongside on-field agronomy assessment."],
        }
    if task_key == "smart_irrigation_fertigation":
        probabilities = result.get("probabilities", {})
        confidence = max(probabilities.values()) if probabilities else None
        return {
            "title": "Irrigation and fertigation result",
            "summary": f"The model returned class {result.get('prediction')}." + (f" Confidence: {_number(float(confidence) * 100)}%." if confidence is not None else ""),
            "highlights": [str(result.get("notice", "Validate this result with an agronomist before acting."))],
        }
    return {"title": "Prediction result", "summary": "The selected model completed successfully.", "highlights": []}


def retrieve_tools(command: str, limit: int = 3) -> list[ToolMatch]:
    """Return the most relevant tool contracts using a small lexical index."""
    normalized = command.casefold()
    crop = _crop_from_command(normalized)
    if crop and any(
        word in normalized for word in ("prediction", "predict", "forecast", "demand")
    ) and not any(
        phrase in normalized
        for phrase in (
            "price",
            "buyer",
            "buyers",
            "irrigation",
            "fertigation",
            "field monitoring",
            "sensor",
            "seasonal",
        )
    ):
        return [ToolMatch("smart_crop_distribution_transparency", 100)]

    matches = []
    for key, phrases in TOOL_KEYWORDS.items():
        score = sum(len(phrase.split()) for phrase in phrases if phrase in normalized)
        task = TASK_BY_KEY[key]
        score += sum(1 for word in task.title.casefold().split() if word in normalized)
        if score:
            matches.append(ToolMatch(key, score))
    return sorted(matches, key=lambda match: match.score, reverse=True)[:limit]


def _named_text(command: str, names: tuple[str, ...]) -> str | None:
    for name in names:
        pattern = rf"\b{name}\s*(?:is|=|:)?\s*([a-z][a-z .-]*?)(?=\s+(?:in|at|cost|quantity|for)\b|[,.;]|$)"
        found = re.search(pattern, command, flags=re.IGNORECASE)
        if found:
            return " ".join(found.group(1).split()).title()
    return None


def _number_after(command: str, names: tuple[str, ...]) -> float | None:
    for name in names:
        found = re.search(rf"\b{name}\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)", command, re.I)
        if found:
            return float(found.group(1))
    return None


def extract_values(command: str, task_key: str) -> dict[str, Any]:
    """Extract only explicit, low-risk values; missing values become questions."""
    crop = _crop_from_command(command) or _named_text(
        command, ("crop", "crop name")
    )
    district = _named_text(command, ("district", "location", "city"))
    if district is None:
        location = re.search(
            r"\b(?:in|at)\s+([a-z][a-z .-]*?)(?=\s+(?:cost|quantity|grade|delivery|year)\b|[,.;]|$)",
            command,
            flags=re.IGNORECASE,
        )
        if location:
            district = " ".join(location.group(1).split()).title()
    # Common compact form: "price for Tomato in Nashik".
    compact = re.search(r"\b(?:for|of)\s+([a-z][a-z -]+?)\s+in\s+([a-z][a-z -]+?)(?=[,.;]|$)", command, re.I)
    if compact:
        crop = crop or compact.group(1).strip().title()
        district = district or compact.group(2).strip().title()
    values: dict[str, Any] = {}
    if crop:
        values["crop_name"] = crop
    if district:
        values["district"] = district

    if task_key in {"intelligent_price_prediction", "seasonal_price_analysis"}:
        values["cost_per_unit"] = _number_after(command, ("cost", "production cost"))
        values["order_quantity"] = _number_after(command, ("quantity", "qty", "order quantity"))
        unit = re.search(r"\b(kg|quintal|tonne|ton)\b", command, re.I)
        if unit:
            values["unit"] = "tonne" if unit.group(1).casefold() == "ton" else unit.group(1).casefold()
        year = _number_after(command, ("year",))
        if task_key == "seasonal_price_analysis" and year:
            values["year"] = int(year)
    elif task_key == "ai_buyer_recommendation":
        values["quantity_kg"] = _number_after(command, ("quantity", "qty"))
        values["expected_price_per_kg"] = _number_after(command, ("expected price", "price"))
    elif task_key == "smart_crop_distribution_transparency":
        grade = re.search(r"\bgrade\s*([abc])\b", command, re.I)
        if grade:
            values["grade"] = grade.group(1).upper()
    return {key: value for key, value in values.items() if value is not None}


REQUIRED_FIELDS = {
    "intelligent_price_prediction": ("crop_name", "district", "cost_per_unit", "order_quantity", "unit"),
    "seasonal_price_analysis": ("crop_name", "district", "cost_per_unit", "order_quantity", "unit"),
    "ai_buyer_recommendation": ("crop_name", "district", "quantity_kg", "expected_price_per_kg"),
    "smart_crop_distribution_transparency": ("crop_name", "district"),
    "market_demand_prediction": ("orders",),
    "smart_field_monitoring": ("features",),
    "smart_irrigation_fertigation": ("features",),
}


def example_command(task_key: str) -> str:
    examples = {
        "intelligent_price_prediction": "Fair price for crop Tomato in district Nagpur, cost 20, quantity 5 kg",
        "seasonal_price_analysis": "Seasonal price for crop Tomato in district Nagpur, cost 20, quantity 5 kg, year 2027",
        "ai_buyer_recommendation": "Find buyers for crop Tomato in district Nashik, quantity 2000, expected price 24",
        "smart_crop_distribution_transparency": "Forecast demand and price for crop Tomato in district Madurai, grade A",
        "market_demand_prediction": "Forecast market demand using my uploaded order history",
        "smart_field_monitoring": "Monitor field with sensor features Soil_Moisture=30, pH=6.5, ...",
        "smart_irrigation_fertigation": "Recommend irrigation with all trained model feature values",
    }
    return examples[task_key]


def chat_response(
    command: str,
    execute: Callable[[str, dict[str, Any]], dict[str, Any]],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve a task, validate extracted request values, then invoke it."""
    if _is_greeting(command):
        return {
            "status": "information",
            "assistant_response": {
                "title": "Welcome to the Agriculture Prediction Assistant",
                "summary": (
                    "Hello. I am your multimodel agriculture assistant. I can use "
                    "seven trained prediction services and explain their results clearly. "
                    "Tell me the crop, location, and the result you want."
                ),
                "highlights": [
                    "I check the selected API/model result before preparing a response.",
                    "I ask for missing inputs instead of guessing them.",
                ],
                "available_services": _service_list(),
            },
        }
    matches = retrieve_tools(command)
    if not matches:
        return {
            "status": "clarification_needed",
            "message": "I can help with demand, prices, seasonal analysis, field sensors, irrigation, buyers, or crop forecasts. Please say which result you need.",
            "suggested_tools": [task.key for task in TASK_BY_KEY.values()],
        }
    task_key = matches[0].key
    # `context` is for data that cannot sensibly be spoken in a chat message,
    # such as an order-history array or a complete sensor-feature dictionary.
    values = {**extract_values(command, task_key), **(context or {})}
    missing = [field for field in REQUIRED_FIELDS[task_key] if field not in values]
    if missing:
        if task_key == "market_demand_prediction" and missing == ["orders"]:
            return {
                "status": "clarification_needed",
                "tool": task_key,
                "route": f"/api/v1/{task_key.replace('_', '-')}",
                "missing_fields": missing,
                "provided_fields": values,
                "message": (
                    "I can forecast demand across all crops and districts without "
                    "you choosing one. I need historical order records to run the "
                    "forecast; provide them as JSON context or use the Streamlit "
                    "client's project dataset."
                ),
                "example": example_command(task_key),
            }
        return {
            "status": "clarification_needed",
            "tool": task_key,
            "route": f"/api/v1/{task_key.replace('_', '-')}",
            "missing_fields": missing,
            "provided_fields": values,
            "message": f"I selected {TASK_BY_KEY[task_key].title}, but need: {', '.join(missing)}.",
            "example": example_command(task_key),
        }
    try:
        result = execute(task_key, values)
    except Exception as error:
        detail = getattr(error, "detail", str(error))
        return {
            "status": "unavailable",
            "tool": task_key,
            "route": f"/api/v1/{task_key.replace('_', '-')}",
            "assistant_response": {
                "title": "The prediction could not be completed",
                "summary": "The selected model did not return a usable result.",
                "highlights": [str(detail)],
            },
        }
    return {
        "status": "completed",
        "tool": task_key,
        "route": f"/api/v1/{task_key.replace('_', '-')}",
        "request": values,
        "message": f"Ran {TASK_BY_KEY[task_key].title}.",
        "assistant_response": present_result(task_key, result),
        "result": result,
    }
