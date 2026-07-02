import streamlit as st
import pandas as pd
import joblib
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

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
# Parsing Helpers
# -------------------------
def clean_fuel_eff_general(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower()
    nums = re.findall(r'\d+\.?\d*', s)
    if not nums:
        return np.nan
    nums = [float(n) for n in nums]
    return sum(nums) / len(nums)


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
            car_df["Seating_Num"] = car_df["Seating"].apply(parse_first_number)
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
# DECISION TREE HELPER
# -------------------------
def show_decision_tree(vehicle_type, model, target_encoder, features):
    if model is None:
        st.error(f"{vehicle_type} Decision Tree model not found!")
        return None
    st.subheader(f"🌳 {vehicle_type} Decision Tree")
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(model, feature_names=features,
              class_names=target_encoder.classes_,
              filled=True, rounded=True, fontsize=10)
    st.pyplot(fig)


# -------------------------
# UI
# -------------------------
st.set_page_config(page_title="Vehicle Finder & Predictor", layout="wide")
st.title("         🐦‍🔥 T-5 PROJECTS 🐦‍🔥     ")
st.title("🚗 🏍 🚚 VEHICLE SALES ANALYSIS 🚗 🏍 🚚")

mode = st.radio("Mode", [
    "User Side (Find Vehicles)",
    "Company Side (Predict Outcome)",
    "View Graphs"
])

# ======================================================
# USER SIDE (FIND VEHICLES)
# ======================================================
if mode == "User Side (Find Vehicles)":
    vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"])
    # ------------------------ CAR ------------------------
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
            results = df[
                (df["Fuel_Efficiency_Numeric"] >= min_mileage) &
                (df["Seating_Num"] >= min_seat) &
                (df["Price_Num"] <= max_price)
            ]
            if results.empty:
                st.warning("No matching cars found.")
            else:
                st.success(f"Found {len(results)} cars")
                show_cols = ["Brand", "Model", "Fuel_Efficiency", "Seating", "Price"]
                show_cols = [c for c in show_cols if c in df.columns]
                st.dataframe(results[show_cols].reset_index(drop=True))

    # ------------------------ BIKE ------------------------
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
            results = df[
                (df["Fuel_Efficiency_Numeric"] >= min_mileage) &
                (df["Engine Capacity (cc)"] >= min_cc) &
                (df["Price_Num"] <= max_price)
            ]
            if results.empty:
                st.warning("No matching bikes found.")
            else:
                st.success(f"Found {len(results)} bikes")
                show_cols = ["Manufacturer", "Model", "Fuel Efficiency (kmpl)", "Engine Capacity (cc)", "Price (INR)"]
                show_cols = [c for c in show_cols if c in df.columns]
                st.dataframe(results[show_cols].reset_index(drop=True))

    # ------------------------ TRUCK ------------------------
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
            results = df[
                (df["Load_Capacity_Num"] >= min_load) &
                (df["Fuel_Efficiency_Numeric"] >= min_mileage) &
                (df["Price_Num"] <= max_price)
            ]
            if results.empty:
                st.warning("No matching trucks found.")
            else:
                st.success(f"Found {len(results)} trucks")
                show_cols = ["Brand", "Model", "Load_Capacity", "Fuel_Efficiency", "Price"]
                show_cols = [c for c in show_cols if c in df.columns]
                st.dataframe(results[show_cols].reset_index(drop=True))

# ==========================
# COMPANY SIDE
# ==========================
elif mode == "Company Side (Predict Outcome)":
    vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"], key="company_vehicle")

    if vehicle == "Car":
        st.header("🏭 Car — Predict Outcome")
        if car_model is None:
            st.error("Car model missing. Run train_vehicle.py!")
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
            st.error("Bike model missing. Run train_vehicle.py!")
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
            st.error("Truck model missing. Run train_vehicle.py!")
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



# ======================================================
# VIEW GRAPHS
# ======================================================
elif mode == "View Graphs":
    st.header("📊 View Vehicle Graphs")

    graph_mode = st.selectbox(
        "Select Graph Type",
        [
            "Normal Graphs", "K-Means Clustering", "Decision Tree",
            "DBSCAN Clustering", "Hierarchical Clustering", "Naive Bayes"
        ]
    )

    # -------------------------
    # NORMAL GRAPHS SECTION
    # -------------------------
    if graph_mode == "Normal Graphs":
        vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"])

        if vehicle == "Car" and st.button("Show Car Graphs"):
            from graph_car import show_car_graph
            fig1, fig2 = show_car_graph(CAR_RAW)
            st.pyplot(fig1)
            if fig2:
                st.pyplot(fig2)

        elif vehicle == "Bike" and st.button("Show Bike Graphs"):
            from graph_bike import show_bike_graph
            fig1, fig2 = show_bike_graph(BIKE_RAW)
            st.pyplot(fig1)
            if fig2:
                st.pyplot(fig2)

        elif vehicle == "Truck" and st.button("Show Truck Graphs"):
            from graph_truck import show_truck_graph
            fig1, fig2 = show_truck_graph(TRUCK_RAW)
            st.pyplot(fig1)
            if fig2:
                st.pyplot(fig2)

    # -------------------------
    # K-MEANS CLUSTERING SECTION
    # -------------------------
    elif graph_mode == "K-Means Clustering":
        km_type = st.selectbox(
            "Select K-Means Dataset",
            ["Car K-Means", "Bike K-Means", "Truck K-Means"]
        )

        if km_type == "Car K-Means":
            from kmeans_car import show_kmeans_car
            fig1, fig2, fig3 = show_kmeans_car(CAR_RAW)
            st.pyplot(fig1)
            st.pyplot(fig2)
            st.pyplot(fig3)

        elif km_type == "Bike K-Means":
            from kmeans_bike import show_kmeans_bike
            fig1, fig2, fig3 = show_kmeans_bike(BIKE_RAW)
            st.pyplot(fig1)
            st.pyplot(fig2)
            st.pyplot(fig3)

        elif km_type == "Truck K-Means":
            from kmeans_truck import show_kmeans_truck
            fig1, fig2, fig3 = show_kmeans_truck(TRUCK_RAW)
            st.pyplot(fig1)
            st.pyplot(fig2)
            st.pyplot(fig3)

    # -------------------------
    # DECISION TREE SECTION
    # -------------------------
    elif graph_mode == "Decision Tree":
        dt_type = st.selectbox(
            "Select Decision Tree Dataset",
            ["Car Decision Tree", "Bike Decision Tree", "Truck Decision Tree"]
        )

        if dt_type == "Car Decision Tree":
            try:
                from decision_tree_car import get_car_decision_tree
                model, target_encoder, features, fig1, fig2 = get_car_decision_tree()
                st.subheader("🌳 Car Decision Tree")
                st.pyplot(fig1)
                st.subheader("🔥 Feature Importance")
                st.pyplot(fig2)
            except Exception as e:
                st.error(f"Car Decision Tree Error: {e}")

        elif dt_type == "Bike Decision Tree":
            try:
                from decision_tree_bike import get_bike_decision_tree
                model, target_encoder, features, fig1, fig2 = get_bike_decision_tree()
                st.subheader("🏍 Bike Decision Tree")
                st.pyplot(fig1)
            except Exception as e:
                st.error(f"Bike Decision Tree Error: {e}")

        elif dt_type == "Truck Decision Tree":
            try:
                from decision_tree_truck import get_truck_decision_tree
                model, target_encoder, features, fig1, fig2 = get_truck_decision_tree()
                st.subheader("🚚 Truck Decision Tree")
                st.pyplot(fig1)
                st.subheader("🔥 Feature Importance")
                st.pyplot(fig2)
            except Exception as e:
                st.error(f"Truck Decision Tree Error: {e}")

    # -------------------------
    # DBSCAN CLUSTERING SECTION
    # -------------------------
    elif graph_mode == "DBSCAN Clustering":
        vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"])

        if vehicle == "Car" and st.button("Show Car DBSCAN"):
            from dbscan_car import show_dbscan_car
            df_numeric, best_eps, best_score, fig1, fig2, output_path, plot_path = show_dbscan_car(CAR_RAW)
            st.subheader(f"📊 Car DBSCAN (eps={best_eps:.2f}, silhouette={best_score:.2f})")
            st.pyplot(fig1)
            st.pyplot(fig2)

        elif vehicle == "Bike" and st.button("Show Bike DBSCAN"):
            from dbscan_bike import show_dbscan_bike
            df_numeric, best_eps, best_score, fig1, fig2, output_path, plot_path = show_dbscan_bike(BIKE_RAW)
            st.subheader(f"📊 Bike DBSCAN (eps={best_eps:.2f}, silhouette={best_score:.2f})")
            st.pyplot(fig1)
            st.pyplot(fig2)

        elif vehicle == "Truck" and st.button("Show Truck DBSCAN"):
            from dbscan_truck import show_dbscan_truck
            df_numeric, best_eps, best_score, fig1, fig2, output_path, plot_path = show_dbscan_truck(TRUCK_RAW)
            st.subheader(f"📊 Truck DBSCAN (eps={best_eps:.2f}, silhouette={best_score:.2f})")
            st.pyplot(fig1)
            st.pyplot(fig2)

    # -------------------------
    # HIERARCHICAL CLUSTERING SECTION
    # -------------------------
    elif graph_mode == "Hierarchical Clustering":
        vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"])

        if vehicle == "Car" and st.button("Show Car Hierarchical"):
            from hierarchical_car import show_hierarchical_car
            df, fig1, fig2, output_path, dendro_path, pca_path = show_hierarchical_car(CAR_RAW)
            st.subheader("📊 Car Hierarchical Clustering")
            st.pyplot(fig1)
            st.pyplot(fig2)

        elif vehicle == "Bike" and st.button("Show Bike Hierarchical"):
            from hierarchical_bike import show_hierarchical_bike
            df, fig1, fig2, output_path, dendro_path, pca_path = show_hierarchical_bike(BIKE_RAW)
            st.subheader("📊 Bike Hierarchical Clustering")
            st.pyplot(fig1)
            st.pyplot(fig2)

        elif vehicle == "Truck" and st.button("Show Truck Hierarchical"):
            from hierarchical_truck import show_hierarchical_truck
            df, fig1, fig2, output_path, dendro_path, pca_path = show_hierarchical_truck(TRUCK_RAW)
            st.subheader("📊 Truck Hierarchical Clustering")
            st.pyplot(fig1)
            st.pyplot(fig2)

    # -------------------------
    # NAIVE BAYES SECTION
    # -------------------------
    elif graph_mode == "Naive Bayes":
        st.header("🤖 Naive Bayes Classification")

        vehicle = st.selectbox("Select Vehicle Type", ["Car", "Bike", "Truck"])
        from naive_bayes_all_datasets import show_naive_bayes

        if vehicle == "Car" and st.button("Show Car Naive Bayes"):
            acc, fig_cm, fig_acc = show_naive_bayes(CAR_RAW, title_name="Car")
            st.subheader(f"🚗 Car Naive Bayes Accuracy: {acc:.2f}")
            st.pyplot(fig_cm)

        elif vehicle == "Bike" and st.button("Show Bike Naive Bayes"):
            acc, fig_cm, fig_acc = show_naive_bayes(BIKE_RAW, title_name="Bike")
            st.subheader(f"🏍 Bike Naive Bayes Accuracy: {acc:.2f}")
            st.pyplot(fig_cm)

        elif vehicle == "Truck" and st.button("Show Truck Naive Bayes"):
            acc, fig_cm, fig_acc = show_naive_bayes(TRUCK_RAW, title_name="Truck")
            st.subheader(f"🚚 Truck Naive Bayes Accuracy: {acc:.2f}")
            st.pyplot(fig_cm)
            


    st.markdown("---")


