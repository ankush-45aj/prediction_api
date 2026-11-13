"""End-to-end analysis and forecasting for synthetic agricultural order data."""

from __future__ import annotations

import argparse
import importlib.util
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WORKBOOK = PROJECT_ROOT / "dataset" / "Agriculture_Buyer_Inventory_Master.xlsx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
TARGET = "Monthly_Demand_kg"
CATEGORICAL_FEATURES = ["Crop_Name", "District"]
NUMERICAL_FEATURES = [
    "Year",
    "Month",
    "Previous_Month_Demand",
    "Previous_2_Month_Demand",
    "Previous_3_Month_Average",
    "Previous_6_Month_Average",
]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
UNIT_TO_KG = {
    "kg": 1.0,
    "kilogram": 1.0,
    "kilograms": 1.0,
    "quintal": 100.0,
    "quintals": 100.0,
    "qtl": 100.0,
    "qtls": 100.0,
    "ton": 1000.0,
    "tons": 1000.0,
    "tonne": 1000.0,
    "tonnes": 1000.0,
    "metric ton": 1000.0,
    "metric tons": 1000.0,
    "mt": 1000.0,
}
PIECE_UNITS = {"piece", "pieces", "pc", "pcs"}
MIN_EVALUATION_MONTHS = 12
MIN_HISTORY_MONTHS = 6


def _standardize_label(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )


def load_source_data(workbook_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")

    orders = pd.read_excel(workbook_path, sheet_name="Buyer_Orders")
    buyers = pd.read_excel(workbook_path, sheet_name="Buyer_Master")
    for frame in (orders, buyers):
        frame.columns = (
            frame.columns.astype(str)
            .str.strip()
            .str.replace(r"\s+", "_", regex=True)
        )
    return orders, buyers


def prepare_orders(raw_orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = raw_orders.copy()
    quantity_column = next(
        (name for name in ("Order_Quantity", "Ordered_Quantity") if name in orders),
        None,
    )
    required = {"Order_ID", "Order_Date", "District", "Crop_Name", "Unit"}
    missing = required.difference(orders.columns)
    if quantity_column is None:
        missing.add("Order_Quantity (or Ordered_Quantity)")
    if missing:
        raise ValueError(f"Buyer_Orders is missing required columns: {sorted(missing)}")
    if quantity_column != "Order_Quantity":
        orders = orders.rename(columns={quantity_column: "Order_Quantity"})

    orders["Order_Date"] = pd.to_datetime(orders["Order_Date"], errors="coerce")
    if orders["Order_Date"].isna().any():
        raise ValueError(
            f"{int(orders['Order_Date'].isna().sum())} order rows have invalid Order_Date values."
        )
    orders["Order_Quantity"] = pd.to_numeric(
        orders["Order_Quantity"], errors="coerce"
    )
    if orders["Order_Quantity"].isna().any():
        raise ValueError("Order_Quantity contains missing or non-numeric values.")
    if (orders["Order_Quantity"] < 0).any():
        raise ValueError("Order_Quantity contains negative values.")

    orders["Order_ID"] = orders["Order_ID"].astype("string").str.strip()
    duplicate_ids = orders[orders.duplicated("Order_ID", keep=False)]
    conflicting_ids = duplicate_ids.groupby("Order_ID", dropna=False).filter(
        lambda group: len(group.drop_duplicates()) > 1
    )
    if not conflicting_ids.empty:
        ids = conflicting_ids["Order_ID"].drop_duplicates().head(10).tolist()
        raise ValueError(f"Order_ID values identify conflicting transactions: {ids}")
    orders = orders.drop_duplicates(subset="Order_ID", keep="first").copy()

    for column in ("Crop_Name", "District"):
        if orders[column].isna().any():
            raise ValueError(f"{column} contains missing values.")
        orders[column] = _standardize_label(orders[column])
    orders["Unit"] = (
        orders["Unit"].astype("string").str.strip().str.casefold()
        .str.replace(r"\s+", " ", regex=True)
    )
    if "Delivery_Status" not in orders.columns and "Deliver_Status" in orders.columns:
        orders = orders.rename(columns={"Deliver_Status": "Delivery_Status"})
    if "Delivery_Status" not in orders.columns:
        orders["Delivery_Status"] = "Unknown"
    orders["Delivery_Status"] = (
        orders["Delivery_Status"].astype("string").str.strip().str.title()
    )
    orders["Is_Cancelled"] = orders["Delivery_Status"].str.contains(
        "cancel", case=False, na=False
    )
    orders["Demand_kg"] = (
        orders["Order_Quantity"] * orders["Unit"].map(UNIT_TO_KG)
    )
    orders["Order_Month"] = orders["Order_Date"].dt.to_period("M").dt.to_timestamp()

    status_analysis = (
        orders.groupby("Delivery_Status", dropna=False)
        .agg(
            Order_Count=("Order_ID", "nunique"),
            Requested_Quantity=("Order_Quantity", "sum"),
            Mass_Demand_kg=("Demand_kg", "sum"),
        )
        .reset_index()
        .sort_values("Order_Count", ascending=False)
    )
    return orders, status_analysis


def build_monthly_demand(orders: pd.DataFrame) -> pd.DataFrame:
    eligible = orders.loc[~orders["Is_Cancelled"] & orders["Demand_kg"].notna()]
    monthly = (
        eligible.groupby(["Crop_Name", "District", "Order_Month"], as_index=False)
        .agg(
            Monthly_Demand_kg=("Demand_kg", "sum"),
            Order_Count=("Order_ID", "nunique"),
        )
        .rename(columns={"Order_Month": "Year_Month"})
        .sort_values(["Crop_Name", "District", "Year_Month"])
        .reset_index(drop=True)
    )
    monthly["Year"] = monthly["Year_Month"].dt.year
    monthly["Month"] = monthly["Year_Month"].dt.month
    return monthly


def build_model_history(monthly: pd.DataFrame) -> pd.DataFrame:
    """Create zero-filled monthly series and strictly backward-looking features."""
    last_month = monthly["Year_Month"].max()
    series: list[pd.DataFrame] = []
    for (crop, district), group in monthly.groupby(["Crop_Name", "District"]):
        first_month = group["Year_Month"].min()
        month_index = pd.date_range(first_month, last_month, freq="MS")
        history = (
            group.set_index("Year_Month")["Monthly_Demand_kg"]
            .reindex(month_index, fill_value=0)
            .rename(TARGET)
            .rename_axis("Year_Month")
            .reset_index()
        )
        history["Crop_Name"] = crop
        history["District"] = district
        history["Year"] = history["Year_Month"].dt.year
        history["Month"] = history["Year_Month"].dt.month
        past = history[TARGET].shift(1)
        history["Previous_Month_Demand"] = past
        history["Previous_2_Month_Demand"] = history[TARGET].shift(2)
        history["Previous_3_Month_Average"] = past.rolling(3, min_periods=3).mean()
        history["Previous_6_Month_Average"] = past.rolling(6, min_periods=6).mean()
        series.append(history)

    if not series:
        raise ValueError("No non-cancelled mass-based monthly demand was found.")
    return pd.concat(series, ignore_index=True).sort_values(
        ["Crop_Name", "District", "Year_Month"]
    )


def crop_and_district_reports(orders: pd.DataFrame, monthly: pd.DataFrame) -> dict[str, pd.DataFrame]:
    eligible = orders.loc[~orders["Is_Cancelled"] & orders["Demand_kg"].notna()]
    crop_report = (
        eligible.groupby("Crop_Name")
        .agg(
            Total_Demand_kg=("Demand_kg", "sum"),
            Total_Orders=("Order_ID", "nunique"),
            Average_Order_kg=("Demand_kg", "mean"),
        )
        .sort_values("Total_Demand_kg", ascending=False)
        .reset_index()
    )
    district_report = (
        eligible.groupby("District")
        .agg(
            Total_Demand_kg=("Demand_kg", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .sort_values("Total_Demand_kg", ascending=False)
        .reset_index()
    )
    crop_district = (
        eligible.groupby(["District", "Crop_Name"])
        .agg(
            Total_Demand_kg=("Demand_kg", "sum"),
            Total_Orders=("Order_ID", "nunique"),
        )
        .reset_index()
    )
    crop_district["Rank"] = crop_district.groupby("District")[
        "Total_Demand_kg"
    ].rank(method="dense", ascending=False).astype(int)
    top_crop_district = crop_district.loc[crop_district["Rank"] == 1].copy()

    pivot = crop_district.pivot(
        index="District", columns="Crop_Name", values="Total_Demand_kg"
    ).fillna(0)
    return {
        "crop_report": crop_report,
        "district_report": district_report,
        "crop_district": crop_district,
        "top_crop_district": top_crop_district,
        "pivot": pivot,
        "top_10_crops": crop_report.head(10),
        "trends": build_trend_report(build_model_history(monthly)),
    }


def build_trend_report(history: pd.DataFrame) -> pd.DataFrame:
    latest = history["Year_Month"].max()
    latest_window = history.loc[
        history["Year_Month"].between(latest - pd.DateOffset(months=2), latest)
    ]
    previous_window = history.loc[
        history["Year_Month"].between(
            latest - pd.DateOffset(months=5), latest - pd.DateOffset(months=3)
        )
    ]
    keys = ["Crop_Name", "District"]
    current = latest_window.groupby(keys)[TARGET].mean().rename("Recent_3_Month_Average_kg")
    previous = previous_window.groupby(keys)[TARGET].mean().rename("Previous_3_Month_Average_kg")
    trends = pd.concat([previous, current], axis=1).reset_index()
    trends["Change_kg"] = (
        trends["Recent_3_Month_Average_kg"] - trends["Previous_3_Month_Average_kg"]
    )
    trends["Change_Percent"] = (
        trends["Change_kg"]
        .div(trends["Previous_3_Month_Average_kg"].replace(0, np.nan))
        .mul(100)
    )
    trends["Trend"] = np.select(
        [
            trends["Change_kg"].isna(),
            trends["Change_kg"] > 0,
            trends["Change_kg"] < 0,
        ],
        ["Insufficient History", "Increasing", "Decreasing"],
        default="Stable",
    )
    return trends.sort_values(["Crop_Name", "District"]).reset_index(drop=True)


def buyer_type_report(orders: pd.DataFrame, buyers: pd.DataFrame) -> pd.DataFrame:
    if "Buyer_ID" not in orders.columns or not {
        "Buyer_ID",
        "Buyer_Type",
    }.issubset(buyers.columns):
        return pd.DataFrame(
            columns=[
                "Buyer_Type",
                "Total_Orders",
                "Total_Demand_kg",
                "Ordering_Buyers",
                "Active_Buyers",
            ]
        )
    buyer_columns = ["Buyer_ID", "Buyer_Type"]
    if "Buyer_Status" in buyers.columns:
        buyer_columns.append("Buyer_Status")
    buyer_types = buyers[buyer_columns].drop_duplicates("Buyer_ID")
    if "Buyer_Status" not in buyer_types.columns:
        buyer_types["Buyer_Status"] = "Unknown"
    eligible = orders.loc[
        ~orders["Is_Cancelled"] & orders["Demand_kg"].notna()
    ].merge(buyer_types, on="Buyer_ID", how="left", validate="many_to_one")
    eligible["Active_Buyer_ID"] = eligible["Buyer_ID"].where(
        eligible["Buyer_Status"].astype("string").str.casefold() == "active"
    )
    return (
        eligible.groupby("Buyer_Type", dropna=False)
        .agg(
            Total_Orders=("Order_ID", "nunique"),
            Total_Demand_kg=("Demand_kg", "sum"),
            Ordering_Buyers=("Buyer_ID", "nunique"),
            Active_Buyers=("Active_Buyer_ID", "nunique"),
        )
        .reset_index()
        .sort_values("Total_Demand_kg", ascending=False)
    )


def make_model(regressor: Any) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
        ]
    )
    return Pipeline(
        [("preprocessor", preprocessor), ("regressor", regressor)]
    )


def model_candidates() -> dict[str, Any]:
    candidates: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }
    if importlib.util.find_spec("xgboost") is not None:
        xgboost_module = importlib.import_module("xgboost")
        xgb_regressor = getattr(xgboost_module, "XGBRegressor")

        candidates["XGBoost"] = xgb_regressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
    return candidates


def evaluate_models(
    history: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, Pipeline, str, pd.Timestamp]:
    supervised = history.dropna(subset=FEATURES + [TARGET]).copy()
    periods = np.sort(supervised["Year_Month"].unique())
    if len(periods) < MIN_EVALUATION_MONTHS:
        raise ValueError(
            f"Only {len(periods)} usable monthly periods remain after feature creation; "
            f"at least {MIN_EVALUATION_MONTHS} are required for chronological evaluation."
        )

    split_position = max(1, int(len(periods) * 0.8))
    split_position = min(split_position, len(periods) - 1)
    validation_start = pd.Timestamp(periods[split_position])
    train = supervised.loc[supervised["Year_Month"] < validation_start]
    validation = supervised.loc[supervised["Year_Month"] >= validation_start]
    if train.empty or validation.empty:
        raise ValueError("Chronological train/validation split produced an empty partition.")

    x_train, y_train = train[FEATURES], train[TARGET]
    x_validation, y_validation = validation[FEATURES], validation[TARGET]
    result_rows: list[dict[str, Any]] = []
    validation_predictions: dict[str, np.ndarray] = {}
    candidates = model_candidates()

    for name, regressor in candidates.items():
        pipeline = make_model(regressor)
        pipeline.fit(x_train, y_train)
        predictions = np.maximum(pipeline.predict(x_validation), 0)
        validation_predictions[name] = predictions
        result_rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_validation, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_validation, predictions)),
                "R2": r2_score(y_validation, predictions),
                "Is_Baseline": False,
            }
        )

    baseline = np.maximum(validation["Previous_Month_Demand"].to_numpy(), 0)
    result_rows.append(
        {
            "Model": "Previous-Month Baseline",
            "MAE": mean_absolute_error(y_validation, baseline),
            "RMSE": np.sqrt(mean_squared_error(y_validation, baseline)),
            "R2": r2_score(y_validation, baseline),
            "Is_Baseline": True,
        }
    )
    evaluation = pd.DataFrame(result_rows).sort_values("MAE").reset_index(drop=True)
    selected_name = (
        evaluation.loc[~evaluation["Is_Baseline"]].sort_values("MAE").iloc[0]["Model"]
    )
    evaluation["Is_Selected"] = evaluation["Model"].eq(selected_name)

    selected = make_model(candidates[selected_name])
    selected.fit(supervised[FEATURES], supervised[TARGET])
    actual_vs_predicted = validation[
        ["Year_Month", "Crop_Name", "District", TARGET]
    ].copy()
    actual_vs_predicted = actual_vs_predicted.rename(
        columns={TARGET: "Actual_Demand_kg"}
    )
    actual_vs_predicted["Predicted_Demand_kg"] = validation_predictions[selected_name]
    actual_vs_predicted["Selected_Model"] = selected_name
    return evaluation, actual_vs_predicted, selected, selected_name, validation_start


def predict_next_month(
    history: pd.DataFrame, model: Pipeline, model_name: str
) -> pd.DataFrame:
    latest_month = history["Year_Month"].max()
    future_month = latest_month + pd.offsets.MonthBegin(1)
    records: list[dict[str, Any]] = []
    for (crop, district), group in history.groupby(["Crop_Name", "District"]):
        group = group.sort_values("Year_Month")
        if len(group) < MIN_HISTORY_MONTHS:
            continue
        past = group[TARGET].to_numpy()
        if len(past) < MIN_HISTORY_MONTHS:
            continue
        records.append(
            {
                "Crop_Name": crop,
                "District": district,
                "Year": future_month.year,
                "Month": future_month.month,
                "Previous_Month_Demand": past[-1],
                "Previous_2_Month_Demand": past[-2],
                "Previous_3_Month_Average": past[-3:].mean(),
                "Previous_6_Month_Average": past[-6:].mean(),
                "History_Months": len(group),
                "Year_Month": future_month,
            }
        )
    if not records:
        raise ValueError(
            f"No crop-district series has {MIN_HISTORY_MONTHS} months of history."
        )

    predictions = pd.DataFrame(records)
    predictions["Predicted_Monthly_Demand_kg"] = np.maximum(
        model.predict(predictions[FEATURES]), 0
    )
    predictions["Selected_Model"] = model_name
    predictions["Rank"] = predictions.groupby("District")[
        "Predicted_Monthly_Demand_kg"
    ].rank(method="dense", ascending=False).astype(int)
    return predictions.sort_values(
        ["District", "Rank", "Crop_Name"]
    ).reset_index(drop=True)


def plot_outputs(
    reports: dict[str, pd.DataFrame],
    monthly: pd.DataFrame,
    evaluation: pd.DataFrame,
    actual_vs_predicted: pd.DataFrame,
    output_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid")

    top = reports["top_10_crops"].sort_values("Total_Demand_kg")
    plt.figure(figsize=(11, 6))
    sns.barplot(data=top, x="Total_Demand_kg", y="Crop_Name", color="#4c956c")
    plt.title("Top 10 Crops by Historical Requested Demand")
    plt.xlabel("Demand (kg)")
    plt.ylabel("Crop")
    plt.tight_layout()
    plt.savefig(output_dir / "top_10_crops.png", dpi=150)
    plt.close()

    districts = reports["district_report"].sort_values("Total_Demand_kg")
    plt.figure(figsize=(11, 7))
    sns.barplot(data=districts, x="Total_Demand_kg", y="District", color="#527da8")
    plt.title("Historical Demand by District")
    plt.xlabel("Demand (kg)")
    plt.ylabel("District")
    plt.tight_layout()
    plt.savefig(output_dir / "district_demand.png", dpi=150)
    plt.close()

    selected_crops = reports["top_10_crops"]["Crop_Name"].tolist()
    heatmap = reports["pivot"].reindex(columns=selected_crops).fillna(0)
    plt.figure(figsize=(14, 8))
    sns.heatmap(heatmap, cmap="YlGnBu", linewidths=0.2)
    plt.title("Historical Demand by District and Top 10 Crops")
    plt.xlabel("Crop")
    plt.ylabel("District")
    plt.tight_layout()
    plt.savefig(output_dir / "crop_district_heatmap.png", dpi=150)
    plt.close()

    trend = (
        monthly.groupby(["Year_Month", "Crop_Name"], as_index=False)
        ["Monthly_Demand_kg"]
        .sum()
    )
    top_series = trend.loc[trend["Crop_Name"].isin(selected_crops)]
    plt.figure(figsize=(13, 6))
    sns.lineplot(
        data=top_series,
        x="Year_Month",
        y="Monthly_Demand_kg",
        hue="Crop_Name",
        marker="o",
    )
    plt.title("Monthly Demand Trends for the Top 10 Historical Crops")
    plt.xlabel("Month")
    plt.ylabel("Demand (kg)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "monthly_demand.png", dpi=150)
    plt.close()

    selected_validation_crops = (
        actual_vs_predicted.groupby("Crop_Name")["Actual_Demand_kg"]
        .sum()
        .nlargest(5)
        .index
    )
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    for axis, crop in zip(axes.flat, selected_validation_crops):
        crop_data = (
            actual_vs_predicted.loc[actual_vs_predicted["Crop_Name"] == crop]
            .groupby("Year_Month", as_index=False)[
                ["Actual_Demand_kg", "Predicted_Demand_kg"]
            ]
            .sum()
            .sort_values("Year_Month")
        )
        axis.plot(
            crop_data["Year_Month"],
            crop_data["Actual_Demand_kg"],
            marker="o",
            label="Actual",
        )
        axis.plot(
            crop_data["Year_Month"],
            crop_data["Predicted_Demand_kg"],
            marker="o",
            label="Predicted",
        )
        axis.set_title(crop)
        axis.set_ylabel("Demand (kg)")
        axis.tick_params(axis="x", rotation=45)
    for axis in axes.flat[len(selected_validation_crops) :]:
        axis.set_visible(False)
    axes.flat[0].legend()
    figure.suptitle("Actual vs Predicted Demand for Top Validation Crops")
    figure.tight_layout()
    figure.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(figure)

    performance = evaluation.sort_values("MAE")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=performance, x="MAE", y="Model", hue="Is_Baseline", dodge=False)
    plt.title("Chronological Validation MAE by Model")
    plt.xlabel("Mean Absolute Error (kg)")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(output_dir / "model_performance.png", dpi=150)
    plt.close()


def write_outputs(
    orders: pd.DataFrame,
    buyers: pd.DataFrame,
    status_analysis: pd.DataFrame,
    monthly: pd.DataFrame,
    history: pd.DataFrame,
    reports: dict[str, pd.DataFrame],
    output_dir: Path,
    model_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    all_mass_orders = orders.loc[orders["Demand_kg"].notna()]
    cancelled = orders.loc[orders["Is_Cancelled"]]
    pieces = orders.loc[orders["Unit"].isin(PIECE_UNITS)]

    orders.to_csv(output_dir / "cleaned_orders.csv", index=False)
    monthly.to_csv(output_dir / "monthly_aggregated_demand.csv", index=False)
    history.to_csv(output_dir / "monthly_model_dataset.csv", index=False)
    status_analysis.to_csv(output_dir / "delivery_status_analysis.csv", index=False)
    cancelled.to_csv(output_dir / "cancelled_orders.csv", index=False)
    pieces.to_csv(output_dir / "pieces_orders_separate.csv", index=False)
    orders.loc[orders["Demand_kg"].isna() & ~orders["Unit"].isin(PIECE_UNITS)].to_csv(
        output_dir / "unsupported_units.csv", index=False
    )
    reports["crop_report"].to_csv(output_dir / "crop_wise_demand.csv", index=False)
    reports["crop_report"].to_csv(output_dir / "eda_crop_wise_demand.csv", index=False)
    reports["top_10_crops"].to_csv(output_dir / "top_10_historical_crops.csv", index=False)
    reports["district_report"].to_csv(output_dir / "district_wise_demand.csv", index=False)
    reports["crop_district"].to_csv(output_dir / "crop_district_demand.csv", index=False)
    reports["top_crop_district"].to_csv(
        output_dir / "top_crop_by_district.csv", index=False
    )
    reports["pivot"].to_csv(output_dir / "crop_district_demand_matrix.csv")
    reports["trends"].to_csv(output_dir / "demand_trends.csv", index=False)
    buyer_type_report(orders, buyers).to_csv(
        output_dir / "buyer_type_demand.csv", index=False
    )
    return {
        "mass_orders": all_mass_orders,
        "cancelled_count": int(cancelled["Order_ID"].nunique()),
        "piece_count": int(pieces["Order_ID"].nunique()),
        "unsupported_unit_count": int(
            (orders["Demand_kg"].isna() & ~orders["Unit"].isin(PIECE_UNITS)).sum()
        ),
        "model_dir": model_dir,
    }


def run_analysis(
    workbook_path: Path = DEFAULT_WORKBOOK,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, Any]:
    raw_orders, buyers = load_source_data(workbook_path)
    orders, status_analysis = prepare_orders(raw_orders)
    monthly = build_monthly_demand(orders)
    history = build_model_history(monthly)
    reports = crop_and_district_reports(orders, monthly)
    paths = write_outputs(
        orders, buyers, status_analysis, monthly, history, reports, output_dir, model_dir
    )

    summary: dict[str, Any] = {
        "data_notice": (
            "All outputs are predictions and analysis based on synthetic historical "
            "demonstration records, not verified real-world agricultural forecasts."
        ),
        "orders_after_deduplication": int(orders["Order_ID"].nunique()),
        "cancelled_orders_analyzed_separately": paths["cancelled_count"],
        "piece_orders_analyzed_separately": paths["piece_count"],
        "unsupported_unit_orders": paths["unsupported_unit_count"],
        "historical_months": int(monthly["Year_Month"].nunique()),
        "prediction_month": str(monthly["Year_Month"].max() + pd.offsets.MonthBegin(1)),
        "xgboost_available": importlib.util.find_spec("xgboost") is not None,
    }

    try:
        evaluation, actual_vs_predicted, model, selected_name, validation_start = (
            evaluate_models(history)
        )
    except ValueError as exc:
        limitation = pd.DataFrame(
            [{"Forecasting_Status": "Insufficient history", "Limitation": str(exc)}]
        )
        limitation.to_csv(output_dir / "model_evaluation.csv", index=False)
        (output_dir / "run_summary.json").write_text(
            json.dumps({**summary, "forecasting_limitation": str(exc)}, indent=2),
            encoding="utf-8",
        )
        warnings.warn(str(exc), RuntimeWarning)
        return summary

    predictions = predict_next_month(history, model, selected_name)
    predictions.to_csv(output_dir / "district_crop_demand_ranking.csv", index=False)
    overall = (
        predictions.groupby(
            ["Year_Month", "Crop_Name", "Selected_Model"], as_index=False
        )["Predicted_Monthly_Demand_kg"]
        .sum()
        .sort_values("Predicted_Monthly_Demand_kg", ascending=False)
    )
    overall["Rank"] = overall["Predicted_Monthly_Demand_kg"].rank(
        method="dense", ascending=False
    ).astype(int)
    overall.to_csv(output_dir / "overall_crop_demand_ranking.csv", index=False)
    overall.head(10).to_csv(output_dir / "top_10_predicted_crops.csv", index=False)

    evaluation.to_csv(output_dir / "model_evaluation.csv", index=False)
    actual_vs_predicted.to_csv(output_dir / "actual_vs_predicted.csv", index=False)
    joblib.dump(model, paths["model_dir"] / "best_demand_model.joblib")
    backend_model_path = (
        PROJECT_ROOT
        / "backend"
        / "models"
        / "market_demand_prediction"
        / "best_demand_model.joblib"
    )
    backend_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, backend_model_path)
    plot_outputs(reports, monthly, evaluation, actual_vs_predicted, output_dir)

    selected_metrics = evaluation.loc[evaluation["Model"] == selected_name].iloc[0]
    baseline_metrics = evaluation.loc[
        evaluation["Model"] == "Previous-Month Baseline"
    ].iloc[0]
    r2_notice = (
        "Low R2; use rankings as a demonstration, not a reliable market forecast."
        if selected_metrics["R2"] < 0.1
        else "Validation R2 is reported for context and does not guarantee future accuracy."
    )
    pd.DataFrame(
        [
            {
                "Selected_Model": selected_name,
                "Selection_Reason": (
                    "Lowest MAE among the available regression models on the shared "
                    "chronological validation period."
                ),
                "Validation_Start": str(validation_start.date()),
                "Selected_MAE_kg": float(selected_metrics["MAE"]),
                "Selected_RMSE_kg": float(selected_metrics["RMSE"]),
                "Selected_R2": float(selected_metrics["R2"]),
                "Baseline_MAE_kg": float(baseline_metrics["MAE"]),
                "Baseline_RMSE_kg": float(baseline_metrics["RMSE"]),
                "Baseline_R2": float(baseline_metrics["R2"]),
                "Selected_MAE_Better_Than_Baseline": bool(
                    selected_metrics["MAE"] < baseline_metrics["MAE"]
                ),
                "Reliability_Notice": r2_notice,
                "Data_Notice": (
                    "Predictions are based on synthetic demonstration records and "
                    "are not verified real-world agricultural forecasts."
                ),
            }
        ]
    ).to_csv(output_dir / "model_selection_report.csv", index=False)

    summary.update(
        {
            "selected_model": selected_name,
            "selected_model_validation_mae_kg": float(selected_metrics["MAE"]),
            "selected_model_validation_rmse_kg": float(selected_metrics["RMSE"]),
            "selected_model_validation_r2": float(selected_metrics["R2"]),
            "previous_month_baseline_mae_kg": float(baseline_metrics["MAE"]),
            "selected_mae_better_than_baseline": bool(
                selected_metrics["MAE"] < baseline_metrics["MAE"]
            ),
            "reliability_notice": r2_notice,
            "selected_model_validation_starts": str(validation_start.date()),
            "validation_predictions": int(len(actual_vs_predicted)),
            "future_crop_district_predictions": int(len(predictions)),
            "best_predicted_crop": str(overall.iloc[0]["Crop_Name"]),
            "best_predicted_demand_kg": float(
                overall.iloc[0]["Predicted_Monthly_Demand_kg"]
            ),
        }
    )
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    summary = run_analysis(args.workbook, args.output_dir, args.model_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
