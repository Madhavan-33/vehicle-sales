import pandas as pd
import numpy as np
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# -------------------------
# File names / paths
# -------------------------
CAR_DATA = "car-2.xlsx"
BIKE_DATA = "bike_2.xlsx"
TRUCK_DATA = "truck_sales.xlsx"

CAR_MODEL = "car_model.pkl"
CAR_TARGET = "car_target_encoder.pkl"
CAR_FEATURES = "car_features.pkl"
CAR_CLEANED = "car_cleaned.pkl"

BIKE_MODEL = "bike_model.pkl"
BIKE_TARGET = "bike_target_encoder.pkl"
BIKE_FEATURES = "bike_features.pkl"
BIKE_CLEANED = "bike_cleaned.pkl"

TRUCK_MODEL = "truck_model.pkl"
TRUCK_TARGET = "truck_target_encoder.pkl"
TRUCK_FEATURES = "truck_features.pkl"
TRUCK_CLEANED = "truck_cleaned.pkl"

# -------------------------
# Helper Functions
# -------------------------
def convert_range(x):
    """Convert '56-57' or '1200–1300' to average, or normal numeric"""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if "-" in s or "–" in s or "—" in s:
        parts = re.split(r"[-–—]", s)
        try:
            nums = [float(p) for p in parts if p.replace('.', '').isdigit()]
            if len(nums) == 2:
                return sum(nums) / 2
        except:
            return np.nan
    try:
        return float(s)
    except:
        return np.nan

def parse_first_number(text):
    if pd.isna(text):
        return np.nan
    nums = re.findall(r'\d+\.?\d*', str(text))
    return float(nums[0]) if nums else np.nan

def clean_fuel_efficiency_general(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower()
    nums = re.findall(r'\d+\.?\d*', s)
    if not nums:
        return np.nan
    nums = [float(n) for n in nums]
    return sum(nums) / len(nums)

def clean_price_to_rupees(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower().replace(",", "").replace("₹", "").strip()
    nums = re.findall(r'\d+\.?\d*', s)
    if not nums:
        return np.nan
    v = float(nums[0])
    if "cr" in s:
        return v * 10000000
    if "l" in s:
        return v * 100000
    if "k" in s:
        return v * 1000
    return v


def clean_seating_lowest(x):
    if pd.isna(x):
        return np.nan
    nums = re.findall(r'\d+', str(x))
    if not nums:
        return np.nan
    nums = sorted([int(n) for n in nums])
    return nums[0]

# -------------------------
# Cleaning Functions
# -------------------------
def clean_car_df(raw_df):
    df = raw_df.copy()
    df.rename(columns=lambda c: c.strip(), inplace=True)
    df["Fuel_Efficiency_Numeric"] = df["Fuel_Efficiency"].apply(clean_fuel_efficiency_general) \
        if "Fuel_Efficiency" in df.columns else np.nan
    df["Seating_Num"] = df["Seating"].apply(clean_seating_lowest) if "Seating" in df.columns else np.nan
    df["Price_Num"] = df["Price"].apply(clean_price_to_rupees) if "Price" in df.columns else np.nan

    numeric_cols = ["Units_Sold", "Airbags_Count", "Horsepower",
                    "Top_Speed", "Market_Share", "Price_Num",
                    "Fuel_Efficiency_Numeric", "Seating_Num"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = df[c].apply(convert_range)
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "Outcome" not in df.columns:
        raise KeyError("Car dataset must contain Outcome column")
    return df[df["Outcome"].notna()].reset_index(drop=True)

def clean_bike_df(raw_df):
    df = raw_df.copy()
    df.rename(columns=lambda c: c.strip(), inplace=True)
    if "Fuel Efficiency (kmpl)" in df.columns:
        df["Fuel_Efficiency_Numeric"] = df["Fuel Efficiency (kmpl)"].apply(clean_fuel_efficiency_general)
    elif "Fuel_Efficiency" in df.columns:
        df["Fuel_Efficiency_Numeric"] = df["Fuel_Efficiency"].apply(clean_fuel_efficiency_general)
    else:
        df["Fuel_Efficiency_Numeric"] = np.nan

    if "Price (INR)" in df.columns:
        df["Price_Num"] = df["Price (INR)"].apply(clean_price_to_rupees)
    elif "Price" in df.columns:
        df["Price_Num"] = df["Price"].apply(clean_price_to_rupees)
    else:
        df["Price_Num"] = np.nan

    numeric_cols = ["Engine Capacity (cc)", "Sales Volume", "YoY Growth (%)",
                    "MoM Growth (%)", "Market Share (%)", "Price_Num", "Fuel_Efficiency_Numeric"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = df[c].apply(convert_range)
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "Outcome" not in df.columns:
        raise KeyError("Bike dataset must contain Outcome column")
    return df[df["Outcome"].notna()].reset_index(drop=True)

def clean_truck_df(raw_df):
    df = raw_df.copy()
    df.rename(columns=lambda c: c.strip(), inplace=True)
    df["Fuel_Efficiency_Numeric"] = df["Fuel_Efficiency"].apply(clean_fuel_efficiency_general) \
        if "Fuel_Efficiency" in df.columns else np.nan

    if "Price (INR)" in df.columns:
        df["Price_Num"] = df["Price (INR)"].apply(clean_price_to_rupees)
    elif "Price" in df.columns:
        df["Price_Num"] = df["Price"].apply(clean_price_to_rupees)
    else:
        df["Price_Num"] = np.nan

    df["Load_Capacity_Num"] = df["Load_Capacity"].apply(parse_first_number) \
        if "Load_Capacity" in df.columns else np.nan

    numeric_cols = ["Units_Sold", "Market_Share (%)", "Price_Num",
                    "Fuel_Efficiency_Numeric", "Load_Capacity_Num"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = df[c].apply(convert_range)
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "Outcome" not in df.columns:
        raise KeyError("Truck dataset must contain Outcome column")
    return df[df["Outcome"].notna()].reset_index(drop=True)

# -------------------------
# Train Functions
# -------------------------
def train_car():
    print("\n--- Loading Car Data ---")
    raw = pd.read_excel(CAR_DATA)
    df = clean_car_df(raw)

    features = ["Fuel_Efficiency_Numeric", "Horsepower", "Top_Speed",
                "Airbags_Count", "Market_Share", "Price_Num", "Seating_Num"]
    for f in features:
        if f not in df.columns:
            df[f] = 0

    X = df[features].fillna(0)
    y_raw = df["Outcome"].astype(str)

    target_enc = LabelEncoder()
    y = target_enc.fit_transform(y_raw)

    strat = y if len(set(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, CAR_MODEL)
    joblib.dump(target_enc, CAR_TARGET)
    joblib.dump(features, CAR_FEATURES)
    joblib.dump(df, CAR_CLEANED)
    print("Car model saved!")

def train_bike():
    print("\n--- Loading Bike Data ---")
    raw = pd.read_excel(BIKE_DATA)
    df = clean_bike_df(raw)

    features = ["Engine Capacity (cc)", "Sales Volume", "YoY Growth (%)",
                "MoM Growth (%)", "Market Share (%)", "Price_Num", "Fuel_Efficiency_Numeric"]
    for f in features:
        if f not in df.columns:
            df[f] = 0

    X = df[features].fillna(0)
    y_raw = df["Outcome"].astype(str)

    target_enc = LabelEncoder()
    y = target_enc.fit_transform(y_raw)

    strat = y if len(set(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, BIKE_MODEL)
    joblib.dump(target_enc, BIKE_TARGET)
    joblib.dump(features, BIKE_FEATURES)
    joblib.dump(df, BIKE_CLEANED)
    print("Bike model saved!")

def train_truck():
    print("\n--- Loading Truck Data ---")
    raw = pd.read_excel(TRUCK_DATA)
    df = clean_truck_df(raw)

    features = ["Units_Sold", "Market_Share (%)", "Price_Num",
                "Fuel_Efficiency_Numeric", "Load_Capacity_Num"]
    for f in features:
        if f not in df.columns:
            df[f] = 0

    X = df[features].fillna(0)
    y_raw = df["Outcome"].astype(str)

    target_enc = LabelEncoder()
    y = target_enc.fit_transform(y_raw)

    strat = y if len(set(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, TRUCK_MODEL)
    joblib.dump(target_enc, TRUCK_TARGET)
    joblib.dump(features, TRUCK_FEATURES)
    joblib.dump(df, TRUCK_CLEANED)
    print("Truck model saved!")

# -------------------------
# Main Execution
# -------------------------
if __name__ == "__main__":
    train_car()
    train_bike()
    train_truck()
    print("\nAll training finished: CAR + BIKE + TRUCK")
