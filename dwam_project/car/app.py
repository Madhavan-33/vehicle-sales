# -------------------------------
# app.py (Final Auto-Retrain Version)
# -------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import pickle, glob, os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# --- Page Setup ---
st.set_page_config(page_title="🚗 Car Finder & Outcome Predictor", layout="wide")
st.title("🚗 Car Finder & Outcome Predictor")
st.markdown("### Find car models or predict their quality (Good / Average / Poor).")

st.divider()

# =====================================================
# 📂 Dataset Selection
# =====================================================
st.sidebar.header("⚙ Configuration")
excel_files = glob.glob("*.xlsx")

if not excel_files:
    st.sidebar.error("❌ No Excel (.xlsx) files found in this folder.")
    st.stop()

dataset_name = st.sidebar.selectbox("Select Dataset File:", excel_files, index=0)
df = pd.read_excel(dataset_name)
st.sidebar.success(f"✅ Loaded: {dataset_name} ({len(df)} rows)")

# =====================================================
# 🧠 Load or Train Model Automatically
# =====================================================
model_file = "optimized_car_dt_model.pkl"
encoder_file = "feature_and_encoders.pkl"

def train_and_save(df):
    """Trains a Decision Tree model automatically if no model exists or dataset changes"""
    if "Outcome" not in df.columns:
        st.error("❌ Dataset must have an 'Outcome' column (Good/Average/Poor).")
        st.stop()

    le_dict = {}
    for col in df.columns:
        if df[col].dtype == "object" or df[col].dtype.name == "category":
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [4, 6, 8, 10, None],
        "min_samples_split": [2, 3, 4],
        "min_samples_leaf": [1, 2, 3],
    }
    dt = DecisionTreeClassifier(random_state=42)
    grid = GridSearchCV(dt, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    acc = accuracy_score(y_test, best_model.predict(X_test))
    st.sidebar.success(f"✅ Model trained successfully (Accuracy: {acc*100:.2f}%)")

    with open(model_file, "wb") as f:
        pickle.dump(best_model, f)
    with open(encoder_file, "wb") as f:
        pickle.dump({"features": X.columns.tolist(), "encoders": le_dict}, f)
    return best_model, le_dict, X.columns.tolist()

# Load or retrain if needed
retrain = False
if not os.path.exists(model_file) or not os.path.exists(encoder_file):
    retrain = True
else:
    try:
        with open(model_file, "rb") as f:
            model = pickle.load(f)
        with open(encoder_file, "rb") as f:
            assets = pickle.load(f)
        FEATURES = assets["features"]
        ENCODERS = assets["encoders"]

        # Check if features match
        if set(FEATURES) != set(df.columns.drop("Outcome")):
            retrain = True
    except Exception:
        retrain = True

if retrain:
    model, ENCODERS, FEATURES = train_and_save(df)
else:
    st.sidebar.info("📦 Loaded existing trained model.")

# =====================================================
# 🔘 BUTTON 1: Find Car Models
# =====================================================
st.subheader("🔍 Find Car Models by Key Features")

with st.form("find_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        price = st.number_input("Max Price (₹)", min_value=100000, step=50000)
        fuel = st.text_input("Fuel Type (Petrol/Diesel/Electric/etc.)")
    with col2:
        mileage = st.number_input("Min Mileage (km/l)", min_value=5.0, max_value=50.0, step=0.5)
        seats = st.number_input("Min Seating Capacity", min_value=2, max_value=10, step=1)
    with col3:
        accel = st.number_input("Max 0-100 Acceleration (sec)", min_value=2.0, max_value=25.0, step=0.5)
        color = st.text_input("Color (optional)")

    submit_find = st.form_submit_button("🔎 Find Matching Cars")

if submit_find:
    filtered = df.copy()

    if "Price" in df.columns:
        filtered = filtered[filtered["Price"].astype(float) <= price]
    if "Mileage" in df.columns:
        filtered = filtered[filtered["Mileage"].astype(float) >= mileage]
    if "Seating Capacity" in df.columns:
        filtered = filtered[filtered["Seating Capacity"].astype(float) >= seats]
    if "0-100 Acceleration" in df.columns:
        filtered = filtered[filtered["0-100 Acceleration"].astype(float) <= accel]
    if fuel and "Fuel Type" in df.columns:
        filtered = filtered[filtered["Fuel Type"].str.contains(fuel, case=False, na=False)]
    if color and "Color" in df.columns:
        filtered = filtered[filtered["Color"].str.contains(color, case=False, na=False)]

    if not filtered.empty and "Car Name" in filtered.columns:
        st.success(f"✅ Found {len(filtered)} matching cars:")
        st.dataframe(filtered[
            ["Car Name", "Price", "Fuel Type", "Mileage", "Seating Capacity", "0-100 Acceleration"]
        ].head(15))
    else:
        st.warning("❌ No cars found for given filters.")

st.divider()

# =====================================================
# 🔘 BUTTON 2: Predict Outcome
# =====================================================
st.subheader("🔮 Predict Car Outcome (Good / Average / Poor)")

user_input = {}

# Auto-detect numeric vs categorical
num_cols, cat_cols = [], []
for feature in FEATURES:
    if feature in df.columns:
        if pd.api.types.is_numeric_dtype(df[feature]):
            num_cols.append(feature)
        else:
            cat_cols.append(feature)
    else:
        if feature in ENCODERS:
            cat_cols.append(feature)
        else:
            num_cols.append(feature)

cols = st.columns(3)

for i, feature in enumerate(FEATURES):
    with cols[i % 3]:
        if feature in cat_cols and feature != "Outcome":
            options = ENCODERS[feature].classes_.tolist() if feature in ENCODERS else []
            user_input[feature] = st.selectbox(f"{feature}", options) if options else st.text_input(f"{feature}")
        else:
            user_input[feature] = st.number_input(f"{feature}", value=0.0)

# Prediction button
if st.button("🎯 Predict Outcome"):
    input_df = pd.DataFrame([user_input])

    for col, le in ENCODERS.items():
        if col in input_df.columns and col != "Outcome":
            try:
                input_df[col] = le.transform(input_df[col])
            except:
                input_df[col] = 0

    input_df = input_df.fillna(0)

    pred_encoded = model.predict(input_df)[0]
    target_le = ENCODERS["Outcome"]
    prediction = target_le.inverse_transform([pred_encoded])[0]
    confidence = np.max(model.predict_proba(input_df)) * 100

    st.success(f"### 🏁 Predicted Outcome: *{prediction}*")
    st.info(f"Confidence: {confidence:.2f}%")

st.markdown("---")
st.caption("Developed by Maddy ✨ | AI-Driven Car Intelligence")