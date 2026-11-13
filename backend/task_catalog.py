"""Route metadata and fallback feature names for the seven project modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    kind: str = "text"
    default: str | float = ""


@dataclass(frozen=True)
class Task:
    key: str
    title: str
    summary: str
    model_features: tuple[Feature, ...]


TASKS = (
    Task(
        "market_demand_prediction",
        "AI-Based Market Demand Prediction",
        "Rank crop demand overall and by district using historical buyer orders.",
        (
            Feature("Crop_Name", "Crop name", default="Tomato"),
            Feature("District", "District", default="Salem"),
            Feature("Year", "Forecast year", "number", 2026),
            Feature("Month", "Forecast month", "number", 11),
            Feature("Previous_Month_Demand", "Previous month demand (kg)", "number", 0),
            Feature("Previous_2_Month_Demand", "Demand 2 months ago (kg)", "number", 0),
            Feature("Previous_3_Month_Average", "Previous 3-month average (kg)", "number", 0),
            Feature("Previous_6_Month_Average", "Previous 6-month average (kg)", "number", 0),
        ),
    ),
    Task(
        "intelligent_price_prediction",
        "Intelligent Price Prediction",
        "Collect farmer price observations, calculate average prices, and use the team model when available.",
        (
            Feature("Crop_Name", "Crop or fruit name", default="Mango"),
            Feature("District", "District", default=""),
        ),
    ),
    Task(
        "seasonal_price_analysis",
        "Seasonal Price Analysis",
        "Compare seasonal prices and run the saved seasonal price model.",
        (
            Feature("Crop_Name", "Crop name", default="Tomato"),
            Feature("District", "District", default=""),
            Feature("Season", "Season", default="Rainy"),
            Feature("Month", "Month number", "number", 7),
        ),
    ),
    Task(
        "smart_field_monitoring",
        "Smart Field Monitoring",
        "Classify field conditions from the supplied sensor model.",
        (
            Feature("Soil_Moisture", "Soil moisture", "number"),
            Feature("Soil_Temperature", "Soil temperature", "number"),
            Feature("Atmospheric_Temperature", "Atmospheric temperature", "number"),
            Feature("Atmospheric_Pressure", "Atmospheric pressure", "number"),
            Feature("pH", "Soil pH", "number"),
            Feature("EC", "Electrical conductivity", "number"),
            Feature("N", "Nitrogen", "number"),
            Feature("P", "Phosphorus", "number"),
            Feature("K", "Potassium", "number"),
            Feature("Air_Humidity", "Air humidity", "number"),
        ),
    ),
    Task(
        "smart_irrigation_fertigation",
        "Smart Irrigation and Fertigation",
        "Predict the irrigation class using the supplied model and its trained feature schema.",
        (
            Feature("features", "Model feature values", "object"),
        ),
    ),
    Task(
        "ai_buyer_recommendation",
        "AI-Based Buyer Recommendation",
        "Find potential buyers for a crop using the team recommendation model.",
        (
            Feature("Crop_Name", "New crop name", default="Dragon Fruit"),
            Feature("District", "District", default=""),
            Feature("Available_Quantity_kg", "Available quantity (kg)", "number", 100),
        ),
    ),
    Task(
        "smart_crop_distribution_transparency",
        "Smart Crop Distribution and Transparency",
        "Forecast crop order demand and clearing price with the supplied forecast bundle.",
        (
            Feature("Crop_Name", "Crop name", default="Tomato"),
            Feature("District", "District", default=""),
            Feature("Available_Quantity_kg", "Available quantity (kg)", "number", 100),
            Feature("Price_per_Unit", "Selling price per kg", "number", 0),
        ),
    ),
)

TASK_BY_KEY = {task.key: task for task in TASKS}
