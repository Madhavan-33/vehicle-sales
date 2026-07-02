import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. CONFIGURATION AND LOADING ARTIFACTS ---
CLEANED_DATA_FILE = 'cleaned_truck_data.csv'
MODEL_FILE = 'truck_rf_model.joblib'
COLUMNS_FILE = 'truck_feature_columns.joblib'


@st.cache_resource
def load_assets():
    """Loads all necessary files (model, data, feature list) using Streamlit's cache."""
    try:
        rfc = joblib.load(MODEL_FILE)
        feature_columns = joblib.load(COLUMNS_FILE)
        # Load the cleaned data for retrieval/filtering
        df_raw = pd.read_csv(CLEANED_DATA_FILE)
        return rfc, feature_columns, df_raw
    except FileNotFoundError as e:
        st.error(f"Error loading required files: {e}. Please run 'train_model_truck.py' first.")
        st.stop()

rfc, feature_columns, df_raw = load_assets()

# --- 2. HELPER FUNCTIONS ---

def get_unique_values(column_name):
    """Retrieves unique values for categorical features from the raw data."""
    return df_raw[column_name].dropna().unique().tolist()

def get_filtered_vehicles(price_range, load_range, brand_val, engine_val, top_n=10):
    """Filters the raw DataFrame based on user inputs for vehicle retrieval (Model Name)."""
    
    df_filtered = df_raw.copy()

    # Apply Filters for Price and Load Capacity
    df_filtered = df_filtered[
        (df_filtered['Price (INR)'] >= price_range[0]) & 
        (df_filtered['Price (INR)'] <= price_range[1])
    ]
    df_filtered = df_filtered[
        (df_filtered['Load_Capacity_Value'] >= load_range[0]) & 
        (df_filtered['Load_Capacity_Value'] <= load_range[1])
    ]

    # Apply Categorical Filters
    if brand_val != 'All':
        df_filtered = df_filtered[df_filtered['Brand'] == brand_val]
    
    if engine_val != 'All':
        df_filtered = df_filtered[df_filtered['Engine_Type'] == engine_val]

    # Select output columns including Brand and Model name
    output_cols = ['Brand', 'Model', 'Price (INR)', 'Load_Capacity_Value', 'Units_Sold', 'Market_Share_High']
    
    if df_filtered.empty:
        return pd.DataFrame(columns=output_cols), 0
    
    # Sort by Units_Sold for relevance
    df_filtered = df_filtered.sort_values(by='Units_Sold', ascending=False).head(top_n)
    
    return df_filtered[output_cols], len(df_filtered)


def prepare_input_for_prediction(user_inputs, feature_columns):
    """Formats user inputs into the correct one-hot encoded structure for the model."""
    
    input_df = pd.DataFrame([user_inputs])
    input_encoded = pd.get_dummies(input_df, drop_first=True)
    
    # Reindex to ensure all columns from training are present (0 if not selected)
    final_input = input_encoded.reindex(columns=feature_columns, fill_value=0)
    
    return final_input


# --- 3. STREAMLIT APP LAYOUT ---

st.set_page_config(page_title="Truck Sales Analysis & Prediction", layout="wide")

st.title("🚛 Truck Sales Market Analyzer")
st.markdown("Use the sidebar filters to find specific truck models and the ML tab to predict market share performance.")

# --- SIDEBAR FOR INPUTS ---
st.sidebar.header("User Feature Inputs")

# Define ranges for sliders based on data
min_price, max_price = int(df_raw['Price (INR)'].min()), int(df_raw['Price (INR)'].max())
min_load, max_load = int(df_raw['Load_Capacity_Value'].min()), int(df_raw['Load_Capacity_Value'].max())

# Input Widgets for Retrieval (Searching Vehicles)
st.sidebar.subheader("Truck Search Criteria")
price_range = st.sidebar.slider(
    "1. Price Range (INR)",
    min_value=min_price,
    max_value=max_price,
    value=(min_price, max_price),
    step=100000
)

load_range = st.sidebar.slider(
    "2. Load Capacity (Tons)",
    min_value=min_load,
    max_value=max_load,
    value=(min_load, max_load),
    step=1
)

brand_options = ['All'] + get_unique_values('Brand')
brand_input = st.sidebar.selectbox("3. Brand", options=brand_options, index=0)

engine_options = ['All'] + get_unique_values('Engine_Type')
engine_input = st.sidebar.selectbox("4. Engine Type", options=engine_options, index=0)


# --- MAIN CONTENT ---

tab1, tab2 = st.tabs(["Vehicle Recommendation/Retrieval", "Market Share Prediction (ML)"])

with tab1:
    st.header("Search Results: Vehicle List (Retrieval)")
    st.markdown("Find the corresponding *vehicle names/models* based on the filters in the sidebar. Results are sorted by Units Sold.")
    
    # Perform filtering
    results_df, count = get_filtered_vehicles(price_range, load_range, brand_input, engine_input)
    
    st.info(f"Found *{count}* matching vehicles.")

    if count > 0:
        # Rename columns for user-friendly display
        results_df.rename(columns={'Load_Capacity_Value': 'Load Capacity (T)', 'Market_Share_High': 'Market Share Rank'}, inplace=True)
        results_df['Market Share Rank'] = results_df['Market Share Rank'].map({1: 'HIGH', 0: 'LOW'})

        st.dataframe(results_df, hide_index=True)
    else:
        st.warning("No vehicles matched your search criteria. Try adjusting the ranges or options.")


with tab2:
    st.header("Predict Market Share Performance (Classification)")
    st.markdown("Input features to predict if a truck will have *HIGH (1)* or *LOW (0)* market share.")
    
    col1, col2, col3 = st.columns(3)
    
    user_inputs = {}
    
    # Numerical Inputs
    with col1:
        user_inputs['Price (INR)'] = st.number_input("Price (INR)", min_value=min_price, max_value=max_price, value=3000000, key='p_price')
        user_inputs['Units_Sold'] = st.number_input("Units Sold", min_value=100, max_value=20000, value=5000, key='p_units')
        user_inputs['Load_Capacity_Value'] = st.number_input("Load Capacity (Tons)", min_value=min_load, max_value=max_load, value=25, key='p_load')
    
    with col2:
        user_inputs['Fuel_Efficiency_Value'] = st.number_input("Fuel Efficiency (kmpl)", min_value=3.0, max_value=15.0, value=6.5, step=0.1, key='p_fuel')
        user_inputs['Sales_Quarter'] = st.selectbox("Sales Quarter", options=get_unique_values('Sales_Quarter'), key='p_qtr')
        user_inputs['Sales_Month'] = st.selectbox("Sales Month", options=get_unique_values('Sales_Month'), key='p_month')
        
    # Categorical Inputs
    with col3:
        user_inputs['Brand'] = st.selectbox("Brand", options=get_unique_values('Brand'), key='p_brand')
        user_inputs['Model'] = st.selectbox("Model", options=get_unique_values('Model'), key='p_model')
        user_inputs['Engine_Type'] = st.selectbox("Engine Type", options=get_unique_values('Engine_Type'), key='p_engine')
        user_inputs['Transmission'] = st.selectbox("Transmission", options=get_unique_values('Transmission'), key='p_trans')
        user_inputs['Variant/Trim'] = st.selectbox("Variant/Trim", options=get_unique_values('Variant/Trim'), key='p_variant')

    # Prediction Button
    if st.button("Predict Market Share Rank", type="primary"):
        try:
            final_input_df = prepare_input_for_prediction(user_inputs, feature_columns)
            
            prediction = rfc.predict(final_input_df)[0]
            
            predicted_rank = "HIGH Market Share (Above Median)" if prediction == 1 else "LOW Market Share (Below or Equal to Median)"
            
            st.success(f"### Predicted Market Share Rank: *{predicted_rank}*")

        except Exception as e:
            st.error(f"Prediction Error: Could not process input. Error: {e}")