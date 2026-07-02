import streamlit as st
import pandas as pd
import joblib
import numpy as np
import re

# -------------------------
# Artifact Filenames
# -------------------------
CAR_MODEL = "car_model.pkl"
CAR_TARGET = "car_target_encoder.pkl"
CAR_FEATURES = "car_features.pkl"
CAR_CLEANED = "car_cleaned.pkl"
CAR_RAW = "car-2.xlsx"

BIKE_MODEL = "bike_model.pkl"
BIKE_TARGET = "bike_target_encoder.pkl"
BIKE_FEATURES = "bike_features.pkl"
BIKE_CLEANED = "bike_cleaned.pkl"
BIKE_RAW = "bike_2.xlsx"

TRUCK_MODEL = "truck_model.pkl"
TRUCK_TARGET = "truck_target_encoder.pkl"
TRUCK_FEATURES = "truck_features.pkl"
TRUCK_CLEANED = "truck_cleaned.pkl"
TRUCK_RAW = "truck_sales.xlsx"

# -------------------------
# Parsing helpers
# -------------------------
def clean_fuel_eff_general(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower()
    nums = re.findall(r'\d+\.?\d*', s)
    if not nums:
        return np.nan
    nums = [float(n) for n in nums]
    return sum(nums)/len(nums)

def clean_price_rupees(x):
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

def parse_first_number(x):
    if pd.isna(x):
        return np.nan
    nums = re.findall(r'\d+\.?\d*', str(x))
    return float(nums[0]) if nums else np.nan

# -------------------------
# Load Models + Data
# -------------------------
@st.cache_data
def load_artifacts():
    # ----------------- CAR -----------------
    try:
        car_model = joblib.load(CAR_MODEL)
        car_target = joblib.load(CAR_TARGET)
        car_features = joblib.load(CAR_FEATURES)
        car_df = joblib.load(CAR_CLEANED)
    except:
        car_model = None
        car_target = None
        car_features = []
        car_df = pd.read_excel(CAR_RAW)
        if "Fuel_Efficiency" in car_df.columns:
            car_df["Fuel_Efficiency_Numeric"] = car_df["Fuel_Efficiency"].apply(clean_fuel_eff_general)
        if "Seating" in car_df.columns:
            car_df["Seating_Num"] = car_df["Seating"].apply(lambda x: parse_first_number(x))
        if "Price" in car_df.columns:
            car_df["Price_Num"] = car_df["Price"].apply(clean_price_rupees)

    # ----------------- BIKE -----------------
    try:
        bike_model = joblib.load(BIKE_MODEL)
        bike_target = joblib.load(BIKE_TARGET)
        bike_features = joblib.load(BIKE_FEATURES)
        bike_df = joblib.load(BIKE_CLEANED)
    except:
        bike_model = None
        bike_target = None
        bike_features = []
        bike_df = pd.read_excel(BIKE_RAW)
        if "Fuel Efficiency (kmpl)" in bike_df.columns:
            bike_df["Fuel_Efficiency_Numeric"] = bike_df["Fuel Efficiency (kmpl)"].apply(clean_fuel_eff_general)
        if "Price (INR)" in bike_df.columns:
            bike_df["Price_Num"] = bike_df["Price (INR)"].apply(clean_price_rupees)

    # ----------------- TRUCK -----------------
    try:
        truck_model = joblib.load(TRUCK_MODEL)
        truck_target = joblib.load(TRUCK_TARGET)
        truck_features = joblib.load(TRUCK_FEATURES)
        truck_df = joblib.load(TRUCK_CLEANED)
    except:
        truck_model = None
        truck_target = None
        truck_features = []
        truck_df = pd.read_excel(TRUCK_RAW)
        if "Fuel_Efficiency" in truck_df.columns:
            truck_df["Fuel_Efficiency_Numeric"] = truck_df["Fuel_Efficiency"].apply(clean_fuel_eff_general)
        if "Price" in truck_df.columns:
            truck_df["Price_Num"] = truck_df["Price"].apply(clean_price_rupees)
        if "Load_Capacity" in truck_df.columns:
            truck_df["Load_Capacity_Num"] = truck_df["Load_Capacity"].apply(parse_first_number)

    return (
        car_model, car_target, car_features, car_df,
        bike_model, bike_target, bike_features, bike_df,
        truck_model, truck_target, truck_features, truck_df
    )

(
    car_model, car_target, car_features, car_df,
    bike_model, bike_target, bike_features, bike_df,
    truck_model, truck_target, truck_features, truck_df
) = load_artifacts()

# -------------------------
# UI
# -------------------------
st.set_page_config(page_title="Vehicle Finder & Predictor", layout="wide")
st.title("🚗 🏍🚚 Vehicle Finder & Outcome Predictor (Car + Bike + Truck)")

mode = st.radio("Mode", [
    "User Side (Find Vehicles)",
    "Company Side (Predict Outcome)",
    "View Graphs"
])

# ==========================
# USER SIDE
# ==========================
if mode == "User Side (Find Vehicles)":
    vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"], key="user_vehicle")

    if vehicle == "Car":
        st.header("🔍 Find Cars")
        c1, c2, c3 = st.columns(3)
        with c1: min_mileage = st.number_input("Minimum Mileage (kmpl)", value=15.0)
        with c2: min_seat = st.number_input("Minimum Seating", value=5)
        with c3: max_price = st.number_input("Maximum Price (₹)", value=1000000.0)

        if st.button("Find Cars"):
            df = car_df.copy()
            df["Fuel_Efficiency_Numeric"] = pd.to_numeric(df["Fuel_Efficiency_Numeric"], errors="coerce")
            df["Seating_Num"] = pd.to_numeric(df["Seating_Num"], errors="coerce")
            df["Price_Num"] = pd.to_numeric(df["Price_Num"], errors="coerce")
            results = df[(df["Fuel_Efficiency_Numeric"] >= min_mileage) &
                         (df["Seating_Num"] >= min_seat) &
                         (df["Price_Num"] <= max_price)]
            if results.empty:
                st.warning("No matching cars found.")
            else:
                st.success(f"Found {len(results)} cars")
                show_cols = [c for c in ["Brand", "Model", "Fuel_Efficiency", "Seating", "Price"] if c in df.columns]
                st.dataframe(results[show_cols].reset_index(drop=True))

    elif vehicle == "Bike":
        st.header("🔍 Find Bikes")
        c1, c2, c3 = st.columns(3)
        with c1: min_mileage = st.number_input("Minimum Mileage (kmpl)", value=40.0)
        with c2: min_cc = st.number_input("Minimum Engine CC", value=100)
        with c3: max_price = st.number_input("Maximum Price (₹)", value=150000.0)

        if st.button("Find Bikes"):
            df = bike_df.copy()
            df["Fuel_Efficiency_Numeric"] = pd.to_numeric(df["Fuel_Efficiency_Numeric"], errors="coerce")
            df["Engine Capacity (cc)"] = pd.to_numeric(df["Engine Capacity (cc)"], errors="coerce")
            df["Price_Num"] = pd.to_numeric(df["Price_Num"], errors="coerce")
            results = df[(df["Fuel_Efficiency_Numeric"] >= min_mileage) &
                         (df["Engine Capacity (cc)"] >= min_cc) &
                         (df["Price_Num"] <= max_price)]
            if results.empty:
                st.warning("No matching bikes found.")
            else:
                st.success(f"Found {len(results)} bikes")
                show_cols = [c for c in ["Manufacturer", "Model", "Fuel Efficiency (kmpl)", "Engine Capacity (cc)", "Price (INR)"] if c in df.columns]
                st.dataframe(results[show_cols].reset_index(drop=True))

    else:
        st.header("🔍 Find Trucks")
        c1, c2, c3 = st.columns(3)
        with c1: min_load = st.number_input("Minimum Load Capacity (tons)", value=2.0)
        with c2: min_mileage = st.number_input("Minimum Mileage (kmpl)", value=5.0)
        with c3: max_price = st.number_input("Maximum Price (₹)", value=2000000.0)

        if st.button("Find Trucks"):
            df = truck_df.copy()
            df["Load_Capacity_Num"] = pd.to_numeric(df["Load_Capacity_Num"], errors="coerce")
            df["Fuel_Efficiency_Numeric"] = pd.to_numeric(df["Fuel_Efficiency_Numeric"], errors="coerce")
            df["Price_Num"] = pd.to_numeric(df["Price_Num"], errors="coerce")
            results = df[(df["Load_Capacity_Num"] >= min_load) &
                         (df["Fuel_Efficiency_Numeric"] >= min_mileage) &
                         (df["Price_Num"] <= max_price)]
            if results.empty:
                st.warning("No matching trucks found.")
            else:
                st.success(f"Found {len(results)} trucks")
                show_cols = [c for c in ["Brand", "Model", "Load_Capacity", "Fuel_Efficiency", "Price"] if c in df.columns]
                st.dataframe(results[show_cols].reset_index(drop=True))

# ==========================
# COMPANY SIDE
# ==========================
elif mode == "Company Side (Predict Outcome)":
    vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"], key="company_vehicle")

    if vehicle == "Car":
        st.header("🏭 Car — Predict Outcome")
        if car_model is None:
            st.error("Car model missing. Run train_web.py!")
        else:
            inputs = {feat: st.number_input(feat.replace("_", " "), value=0.0, step=1.0 if "Price" in feat else 0.1) for feat in car_features}
            if st.button("Predict Car Outcome"):
                X = pd.DataFrame([[inputs[f] for f in car_features]], columns=car_features)
                pred = car_model.predict(X)[0]
                label = car_target.inverse_transform([pred])[0]
                st.success(f"Predicted Outcome: **{label}**")
                if hasattr(car_model, "predict_proba"):
                    probs = car_model.predict_proba(X)[0]
                    classes = car_target.inverse_transform(list(range(len(probs))))
                    st.table(pd.DataFrame({"Outcome": classes, "Probability": probs}))

    elif vehicle == "Bike":
        st.header("🏭 Bike — Predict Outcome")
        if bike_model is None:
            st.error("Bike model missing. Run train_web.py!")
        else:
            inputs = {feat: st.number_input(feat.replace("_", " "), value=0.0, step=1.0 if "Price" in feat else 0.1) for feat in bike_features}
            if st.button("Predict Bike Outcome"):
                X = pd.DataFrame([[inputs[f] for f in bike_features]], columns=bike_features)
                pred = bike_model.predict(X)[0]
                label = bike_target.inverse_transform([pred])[0]
                st.success(f"Predicted Outcome: **{label}**")
                if hasattr(bike_model, "predict_proba"):
                    probs = bike_model.predict_proba(X)[0]
                    classes = bike_target.inverse_transform(list(range(len(probs))))
                    st.table(pd.DataFrame({"Outcome": classes, "Probability": probs}))

    else:
        st.header("🏭 Truck — Predict Outcome")
        if truck_model is None:
            st.error("Truck model missing. Run train_web.py!")
        else:
            inputs = {feat: st.number_input(feat.replace("_", " "), value=0.0, step=1.0 if "Price" in feat else 0.1) for feat in truck_features}
            if st.button("Predict Truck Outcome"):
                X = pd.DataFrame([[inputs[f] for f in truck_features]], columns=truck_features)
                pred = truck_model.predict(X)[0]
                label = truck_target.inverse_transform([pred])[0]
                st.success(f"Predicted Outcome: **{label}**")
                if hasattr(truck_model, "predict_proba"):
                    probs = truck_model.predict_proba(X)[0]
                    classes = truck_target.inverse_transform(list(range(len(probs))))
                    st.table(pd.DataFrame({"Outcome": classes, "Probability": probs}))

# ==========================
# VIEW GRAPHS
# ==========================

elif mode == "View Graphs":
    st.header("📊 View Vehicle Graphs")
    vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"], key="graph_vehicle")

    if vehicle == "Car" and st.button("Show Car Graph"):
        from graph_car import show_car_graph
        fig1, fig2 = show_car_graph(CAR_RAW)
        st.subheader("Brands and Their Models")
        st.pyplot(fig1)
        if fig2 is not None:
            st.subheader("Month-wise Units Sold by Brand")
            st.pyplot(fig2)

    elif vehicle == "Bike" and st.button("Show Bike Graph"):
        from graph_bike import show_bike_graph
        fig1, fig2 = show_bike_graph(BIKE_RAW)
        st.subheader("Manufacturers and Their Models")
        st.pyplot(fig1)
        if fig2 is not None:
            st.subheader("Sales Volume by Manufacturer")
            st.pyplot(fig2)

    elif vehicle == "Truck" and st.button("Show Truck Graph"):
        from graph_truck import show_truck_graph
        fig1, fig2 = show_truck_graph(TRUCK_RAW)
        st.subheader("Brands and Their Models")
        st.pyplot(fig1)
        if fig2 is not None:
            st.subheader("Units Sold by Brand")
            st.pyplot(fig2)


st.markdown("---")
