"""
Inference & Matching Module for Task 6: AI/ML Buyer Matching & Recommendation
Provides `recommend_top_buyers(lot_id, top_k=5)` which scores all candidate buyers
against a target harvest lot and generates ranked recommendations with explanation features:
proximity match, price compatibility, and volume capacity.
"""

import os
import sqlite3
import joblib
import numpy as np
import pandas as pd


def get_default_paths():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(base_dir, "data")
    db_path = os.path.join(data_dir, "Agriculture_Relational.sqlite")
    local_model_path = os.path.join(base_dir, "models", "buyer_matcher.pkl")
    project_model_path = os.path.abspath(
        os.path.join(
            base_dir,
            "..",
            "..",
            "backend",
            "models",
            "ai_buyer_recommendation",
            "buyer_matcher.pkl",
        )
    )
    model_path = (
        local_model_path
        if os.path.isfile(local_model_path)
        else project_model_path
    )
    return data_dir, db_path, model_path


def load_model_artifact(model_path: str = None):
    if model_path is None:
        _, _, model_path = get_default_paths()
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model artifact not found at {model_path}. "
            f"Please run 'python src/train_buyer_matcher.py' first."
        )
    return joblib.load(model_path)


def get_lot_details(lot_id: str, db_path: str = None, data_dir: str = None) -> dict:
    """
    Retrieves lot details from SQLite database or CSV.
    Supports 'LOT_0001', 'LOT_1', or raw integer/string '1'.
    """
    if db_path is None or data_dir is None:
        d_dir, d_path, _ = get_default_paths()
        db_path = db_path or d_path
        data_dir = data_dir or d_dir

    raw_lot_id = str(lot_id).strip()
    candidate_ids = [raw_lot_id]
    if raw_lot_id.isdigit():
        candidate_ids.append(f"LOT_{int(raw_lot_id):04d}")
    elif raw_lot_id.upper().startswith("LOT_"):
        num_part = raw_lot_id[4:]
        if num_part.isdigit():
            candidate_ids.append(f"LOT_{int(num_part):04d}")

    df_lots = pd.DataFrame()
    df_crops = pd.DataFrame()

    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        for cid in candidate_ids:
            df_lots = pd.read_sql("SELECT * FROM Farm_Lots WHERE Lot_ID = ?", conn, params=(cid,))
            if not df_lots.empty:
                break
        df_crops = pd.read_sql("SELECT * FROM Crop_Master", conn)
        conn.close()
    else:
        lots_csv = os.path.join(data_dir, "Farm_Lots.csv")
        crops_csv = os.path.join(data_dir, "Crop_Master.csv")
        if os.path.exists(lots_csv):
            all_lots = pd.read_csv(lots_csv)
            for cid in candidate_ids:
                df_lots = all_lots[all_lots["Lot_ID"] == cid]
                if not df_lots.empty:
                    break
        df_crops = pd.read_csv(crops_csv) if os.path.exists(crops_csv) else pd.DataFrame()

    if df_lots.empty:
        raise ValueError(f"Harvest lot '{lot_id}' not found in inventory.")

    lot = df_lots.iloc[0].to_dict()
    if not df_crops.empty:
        crop_info = df_crops[df_crops["Crop_ID"] == lot["Crop_ID"]]
        if not crop_info.empty:
            c_row = crop_info.iloc[0]
            lot["Typical_Shelf_Life_Days"] = c_row.get("Typical_Shelf_Life_Days", 14)
            lot["Indicative_Base_Price_Per_KG"] = c_row.get("Indicative_Base_Price_Per_KG", lot["Expected_Price_Per_KG"])
        else:
            lot["Typical_Shelf_Life_Days"] = 14
            lot["Indicative_Base_Price_Per_KG"] = lot["Expected_Price_Per_KG"]
    else:
        lot["Typical_Shelf_Life_Days"] = 14
        lot["Indicative_Base_Price_Per_KG"] = lot["Expected_Price_Per_KG"]

    return lot


def recommend_top_buyers(lot_id: str = None, lot_dict: dict = None, top_k: int = 5,
                         data_dir: str = None, db_path: str = None, model_path: str = None) -> pd.DataFrame:
    """
    Scores all candidate buyers for an available harvest lot and returns the top-K
    ranked matches with detailed explanation features:
    1. Proximity Match (District alignment and logistical viability)
    2. Price Compatibility (Expected lot price vs buyer willingness-to-pay ceiling)
    3. Volume Capacity (Lot quantity vs buyer preferred batch size and historical volume)
    """
    d_dir, d_path, m_path = get_default_paths()
    data_dir = data_dir or d_dir
    db_path = db_path or d_path
    model_path = model_path or m_path

    # 1. Resolve Lot Details
    if lot_dict is not None:
        lot = lot_dict.copy()
        if "Indicative_Base_Price_Per_KG" not in lot:
            lot["Indicative_Base_Price_Per_KG"] = lot.get("Expected_Price_Per_KG", 25.0)
        if "Typical_Shelf_Life_Days" not in lot:
            lot["Typical_Shelf_Life_Days"] = 14
        if "District" not in lot:
            lot["District"] = "Nashik"
        if "Grade" not in lot:
            lot["Grade"] = "A"
        if "Quantity_KG" not in lot:
            lot["Quantity_KG"] = 5000
    elif lot_id is not None:
        lot = get_lot_details(lot_id, db_path=db_path, data_dir=data_dir)
    else:
        raise ValueError("Either 'lot_id' or 'lot_dict' must be provided.")

    # 2. Load ML Model Artifact
    artifact = load_model_artifact(model_path)
    pipeline = artifact["pipeline"]
    num_features = artifact["num_features"]
    cat_features = artifact["cat_features"]
    median_fulfil = artifact["median_fulfilment_rate"]
    max_days = artifact["max_days_since_purchase"]

    # 3. Load Candidate Buyers & Preferences
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        df_buyers = pd.read_sql("SELECT * FROM Buyer_Master", conn)
        try:
            df_prefs = pd.read_sql("SELECT * FROM Buyer_Preferences", conn)
        except Exception:
            df_prefs = pd.DataFrame()
        conn.close()
    else:
        df_buyers = pd.read_csv(os.path.join(data_dir, "Buyer_Master.csv"))
        pref_file = os.path.join(data_dir, "Buyer_Preferences.csv")
        df_prefs = pd.read_csv(pref_file) if os.path.exists(pref_file) else pd.DataFrame()

    # 4. Formulate scoring records for all active buyers
    lot_crop_id = lot.get("Crop_ID", "C101")
    lot_grade = str(lot.get("Grade", "A")).upper()
    lot_qty = float(lot.get("Quantity_KG", 5000))
    lot_price = float(lot.get("Expected_Price_Per_KG", 25.0))
    lot_district = str(lot.get("District", "Nashik")).strip()
    shelf_life = float(lot.get("Typical_Shelf_Life_Days", 14))
    base_price = float(lot.get("Indicative_Base_Price_Per_KG", lot_price))
    price_ratio = lot_price / (base_price if base_price > 0 else lot_price)

    grade_numeric = {"A": 3, "B": 2, "C": 1}
    lot_grade_num = grade_numeric.get(lot_grade, 2)

    scoring_rows = []
    explanation_rows = []

    for _, buyer in df_buyers.iterrows():
        b_id = buyer["Buyer_ID"]
        is_new = int(buyer.get("Is_New_Buyer", False))
        
        # Check buyer preference for this crop
        if not df_prefs.empty and "Buyer_ID" in df_prefs.columns and "Crop_ID" in df_prefs.columns:
            b_crop_prefs = df_prefs[(df_prefs["Buyer_ID"] == b_id) & (df_prefs["Crop_ID"] == lot_crop_id)]
            has_pref = not b_crop_prefs.empty
            pref = b_crop_prefs.iloc[0] if has_pref else None
        else:
            has_pref = False
            pref = None

        # Impute cold-start buyer features
        comp_orders = 0.0 if is_new else (float(buyer["Completed_Purchase_Order_Count"]) if pd.notna(buyer["Completed_Purchase_Order_Count"]) else 0.0)
        tot_qty = 0.0 if is_new else (float(buyer["Total_Accepted_Quantity_KG"]) if pd.notna(buyer["Total_Accepted_Quantity_KG"]) else 0.0)
        fulfil_rate = median_fulfil if (is_new or pd.isna(buyer["Historical_Fulfilment_Rate"])) else float(buyer["Historical_Fulfilment_Rate"])
        days_since = (max_days + 30.0) if (is_new or pd.isna(buyer["Days_Since_Last_Purchase"])) else float(buyer["Days_Since_Last_Purchase"])

        # ML Feature vector row
        feature_row = {
            "Requested_Quantity_KG": lot_qty,
            "Indicative_Price_Ratio": price_ratio,
            "Price_Ratio_Dev": price_ratio - 1.0,
            "Completed_Purchase_Order_Count": comp_orders,
            "Total_Accepted_Quantity_KG": tot_qty,
            "Historical_Fulfilment_Rate_Imputed": fulfil_rate,
            "Days_Since_Last_Purchase_Imputed": days_since,
            "Typical_Shelf_Life_Days": shelf_life,
            "Shelf_Life_Urgency": 1.0 / (shelf_life + 1.0),
            "Buyer_Activity_Index": comp_orders / (days_since + 1.0),
            "Is_New_Buyer": is_new,
            "Buyer_Type": buyer["Buyer_Type"],
            "District": buyer["District"],
            "Grade": lot_grade
        }
        scoring_rows.append(feature_row)

        # Compute Explanation Features
        # 1. Proximity Match
        buyer_dist = str(buyer["District"]).strip()
        is_dist_match = (buyer_dist.lower() == lot_district.lower())
        if is_dist_match:
            proximity_label = "Optimal (Same District)"
            proximity_desc = f"Direct local fulfillment within {lot_district}; zero transit delay."
        else:
            proximity_label = "Inter-District Transit"
            proximity_desc = f"Requires regional dispatch from {lot_district} to {buyer_dist}."

        # 2. Price Compatibility
        buyer_max_price = float(pref["Max_Price_Per_KG"]) if (has_pref and pref is not None and not pd.isna(pref["Max_Price_Per_KG"])) else (base_price * 1.15)
        price_diff = buyer_max_price - lot_price
        if price_diff >= 0:
            price_compat_label = f"Compatible (+₹{price_diff:.2f}/kg margin)"
            price_compat_desc = f"Lot price (₹{lot_price:.2f}/kg) is well below buyer ceiling (₹{buyer_max_price:.2f}/kg)."
        else:
            price_compat_label = f"Tight (₹{abs(price_diff):.2f}/kg above ceiling)"
            price_compat_desc = f"Lot price (₹{lot_price:.2f}/kg) exceeds buyer standard ceiling (₹{buyer_max_price:.2f}/kg)."

        # 3. Volume Capacity
        buyer_pref_qty = float(pref["Preferred_Quantity_KG"]) if (has_pref and pref is not None and not pd.isna(pref["Preferred_Quantity_KG"])) else (5000.0)
        vol_ratio = lot_qty / buyer_pref_qty if buyer_pref_qty > 0 else 1.0
        
        if 0.70 <= vol_ratio <= 1.30:
            volume_label = "High Alignment (Exact Batch)"
            volume_desc = f"Lot size ({lot_qty:,.0f} kg) fits buyer regular batch ({buyer_pref_qty:,.0f} kg)."
        elif vol_ratio < 0.70:
            volume_label = "Easily Absorbed (Small Lot)"
            volume_desc = f"Lot size ({lot_qty:,.0f} kg) is below buyer max capacity ({buyer_pref_qty:,.0f} kg)."
        else:
            volume_label = "High Volume (Multi-Batch)"
            volume_desc = f"Lot size ({lot_qty:,.0f} kg) exceeds single-order preference ({buyer_pref_qty:,.0f} kg)."

        min_grade_pref = str(pref["Min_Grade"]).upper() if (has_pref and pref is not None) else "B"
        pref_grade_num = grade_numeric.get(min_grade_pref, 2)
        grade_compatible = (lot_grade_num >= pref_grade_num)

        explanation_rows.append({
            "Buyer_ID": b_id,
            "Buyer_Name": buyer["Buyer_Name"],
            "Buyer_Type": buyer["Buyer_Type"],
            "District": buyer["District"],
            "State": buyer.get("State", "Maharashtra"),
            "Contact_Number": buyer.get("Contact_Number", "N/A"),
            "Email": buyer.get("Email", "N/A"),
            "Is_New_Buyer": bool(buyer.get("Is_New_Buyer", False)),
            "Historical_Orders": int(comp_orders),
            "Fulfilment_Rate": f"{fulfil_rate:.1%}" if not is_new else "New Buyer (Prior Default)",
            "Proximity_Match": proximity_label,
            "Proximity_Details": proximity_desc,
            "Price_Compatibility": price_compat_label,
            "Price_Details": price_compat_desc,
            "Volume_Capacity": volume_label,
            "Volume_Details": volume_desc,
            "Grade_Compatible": grade_compatible,
            "Has_Explicit_Preference": has_pref
        })

    # 5. Model Inference: Score all candidate buyers
    df_features = pd.DataFrame(scoring_rows)
    X_score = df_features[num_features + cat_features]
    predicted_probs = pipeline.predict_proba(X_score)[:, 1]

    df_results = pd.DataFrame(explanation_rows)
    df_results["Predicted_Conversion_Prob"] = predicted_probs
    df_results["Score_Pct"] = (predicted_probs * 100.0).round(1)

    def get_tier(prob):
        if prob >= 0.80:
            return "Exceptional Match"
        elif prob >= 0.65:
            return "Strong Match"
        elif prob >= 0.45:
            return "Moderate Fit"
        else:
            return "Low Viability"

    df_results["Match_Tier"] = df_results["Predicted_Conversion_Prob"].apply(get_tier)
    df_results = df_results.sort_values(by="Predicted_Conversion_Prob", ascending=False).reset_index(drop=True)
    df_results["Rank"] = range(1, len(df_results) + 1)

    return df_results.head(top_k).copy()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recommend top candidate buyers for a crop harvest lot.")
    parser.add_argument("--lot", type=str, default="LOT_0001", help="Lot ID from Farm_Lots")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top buyers to recommend")
    args = parser.parse_args()

    print(f"\n=================================================================")
    print(f"Top-{args.top_k} Recommended Buyers for Lot '{args.lot}':")
    print(f"=================================================================\n")
    try:
        recommendations = recommend_top_buyers(lot_id=args.lot, top_k=args.top_k)
        for _, row in recommendations.iterrows():
            print(f"Rank #{row['Rank']}: {row['Buyer_Name']} ({row['Buyer_Type']})")
            print(f"  • Conversion Score : {row['Score_Pct']}% [{row['Match_Tier']}]")
            print(f"  • District & State : {row['District']}, {row['State']}")
            print(f"  • Contact          : {row['Contact_Number']} | {row['Email']}")
            print(f"  • Proximity Match  : {row['Proximity_Match']} - {row['Proximity_Details']}")
            print(f"  • Price Match      : {row['Price_Compatibility']}")
            print(f"  • Volume Fit       : {row['Volume_Capacity']}")
            print(f"  • Historical Orders: {row['Historical_Orders']} | Fulfilment: {row['Fulfilment_Rate']}")
            print("-" * 65)
    except Exception as e:
        print(f"Error during recommendation: {e}")
