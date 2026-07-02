import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. CONFIGURATION AND LOADING ARTIFACTS ---
# File names from the training script
MODEL_FILE = 'random_forest_model.joblib'
ENCODER_FILE = 'label_encoder.joblib'
COLUMNS_FILE = 'feature_columns.joblib'
DATA_FILE = 'bike_2.csv'

@st.cache_resource
def load_assets():
    """Loads all necessary files (model, data, encoders) using Streamlit's cache."""
    try:
        rfc = joblib.load(MODEL_FILE)
        le = joblib.load(ENCODER_FILE)
        feature_columns = joblib.load(COLUMNS_FILE)
        df_raw = pd.read_csv(DATA_FILE)
        return rfc, le, feature_columns, df_raw
    except FileNotFoundError as e:
        st.error(f"Error loading required files: {e}. Please run 'train_model.py' first.")
        st.stop()

rfc, le, feature_columns, df_raw = load_assets()


# --- 2. HELPER FUNCTIONS ---

def get_unique_values(column_name):
    """Retrieves unique values for categorical features from the raw data."""
    return df_raw[column_name].dropna().unique().tolist()

def get_filtered_vehicles(price_range, engine_range, segment_val, type_val, top_n=10):
    """Filters the raw DataFrame based on user inputs for vehicle retrieval."""
    
    df_filtered = df_raw.copy()
    
    # Simple imputation for filtering consistency
    df_filtered['Engine Capacity (cc)'].fillna(df_filtered['Engine Capacity (cc)'].median(), inplace=True)

    # Apply Filters
    df_filtered = df_filtered[
        (df_filtered['Price (INR)'] >= price_range[0]) & 
        (df_filtered['Price (INR)'] <= price_range[1])
    ]
    df_filtered = df_filtered[
        (df_filtered['Engine Capacity (cc)'] >= engine_range[0]) & 
        (df_filtered['Engine Capacity (cc)'] <= engine_range[1])
    ]

    if segment_val != 'All':
        df_filtered = df_filtered[df_filtered['Segment'] == segment_val]
    
    if type_val != 'All':
        df_filtered = df_filtered[df_filtered['Propulsion Type'] == type_val]

    # Output columns
    output_cols = ['Manufacturer', 'Model', 'Segment', 'Price (INR)', 'Engine Capacity (cc)', 'Fuel Efficiency (kmpl)', 'Customer Opinion']
    
    if df_filtered.empty:
        return pd.DataFrame(columns=output_cols), 0
    
    # Sort by Sales Volume for relevance
    df_filtered = df_filtered.sort_values(by='Sales Volume', ascending=False).head(top_n)
    
    return df_filtered[output_cols], len(df_filtered)


def prepare_input_for_prediction(user_inputs, feature_columns):
    """Formats user inputs into the correct one-hot encoded structure for the model."""
    
    # 1. Create a Series from user inputs
    input_df = pd.DataFrame([user_inputs])
    
    # 2. Apply One-Hot Encoding
    input_encoded = pd.get_dummies(input_df, drop_first=True)
    
    # 3. Reindex to ensure all columns from training are present (0 if not selected)
    final_input = input_encoded.reindex(columns=feature_columns, fill_value=0)
    
    return final_input


# --- 3. STREAMLIT APP LAYOUT ---

st.set_page_config(page_title="Bike Market Analysis & Recommendation", layout="wide")

st.title("🏍 Bike Market Insights & Customer Opinion Predictor")
st.markdown("Use the sidebar filters to find specific vehicles and the ML tab to predict customer opinion.")

# --- SIDEBAR FOR INPUTS ---
st.sidebar.header("User Feature Inputs")

# Define ranges for sliders
min_price, max_price = int(df_raw['Price (INR)'].min()), int(df_raw['Price (INR)'].max())
min_engine, max_engine = int(df_raw['Engine Capacity (cc)'].min()), int(df_raw['Engine Capacity (cc)'].max())
if np.isnan(min_engine): min_engine, max_engine = 100, 500


# Input Widgets for Retrieval (Searching Vehicles)
st.sidebar.subheader("Vehicle Search Criteria")
price_range = st.sidebar.slider(
    "1. Price Range (INR)",
    min_value=min_price,
    max_value=max_price,
    value=(min_price, max_price),
    step=5000
)

engine_range = st.sidebar.slider(
    "2. Engine Capacity (cc)",
    min_value=min_engine,
    max_value=max_engine,
    value=(min_engine, max_engine),
    step=50
)

segment_options = ['All'] + get_unique_values('Segment')
segment_input = st.sidebar.selectbox("3. Segment", options=segment_options, index=0)

propulsion_options = ['All'] + get_unique_values('Propulsion Type')
propulsion_input = st.sidebar.selectbox("4. Propulsion Type", options=propulsion_options, index=0)


# --- MAIN CONTENT ---

tab1, tab2 = st.tabs(["Vehicle Recommendation/Retrieval", "Customer Opinion Prediction (ML)"])

with tab1:
    st.header("Search Results: Vehicle List (Retrieval)")
    st.markdown("Find vehicles based on the filters in the sidebar. Results are sorted by Sales Volume.")
    
    # Perform filtering
    results_df, count = get_filtered_vehicles(price_range, engine_range, segment_input, propulsion_input)
    
    st.info(f"Found *{count}* matching vehicles.")

    if count > 0:
        st.dataframe(results_df, hide_index=True)
    else:
        st.warning("No vehicles matched your search criteria. Try adjusting the ranges or options.")


with tab2:
    st.header("Predict Customer Opinion (Classification)")
    st.markdown("Input the features of a bike to predict the likelihood of *'Good', **'Better', or **'Worst'* customer opinion.")
    
    # Inputs for Model Prediction (must use columns that were used for training)
    
    col1, col2, col3 = st.columns(3)
    
    user_inputs = {}
    
    # Numerical Inputs
    with col1:
        user_inputs['Price (INR)'] = st.number_input("Price (INR)", min_value=10000, max_value=500000, value=80000, key='p_price')
        user_inputs['Sales Volume'] = st.number_input("Sales Volume (units)", min_value=100, max_value=200000, value=50000, key='p_sales')
        user_inputs['Engine Capacity (cc)'] = st.number_input("Engine Capacity (cc)", min_value=100.0, max_value=1000.0, value=150.0, step=10.0, key='p_engine')
    
    with col2:
        user_inputs['YoY Growth (%)'] = st.number_input("YoY Growth (%)", min_value=-50.0, max_value=100.0, value=5.0, step=0.1, key='p_yoy')
        user_inputs['MoM Growth (%)'] = st.number_input("MoM Growth (%)", min_value=-50.0, max_value=100.0, value=2.0, step=0.1, key='p_mom')
        user_inputs['Market Share (%)'] = st.number_input("Market Share (%)", min_value=0.1, max_value=50.0, value=5.0, step=0.1, key='p_market')
        
    # Categorical Inputs (must match categories used in training)
    with col3:
        user_inputs['Segment'] = st.selectbox("Segment", options=get_unique_values('Segment'), key='p_segment')
        user_inputs['Propulsion Type'] = st.selectbox("Propulsion Type", options=get_unique_values('Propulsion Type'), key='p_prop')
        user_inputs['Sales Channel'] = st.selectbox("Sales Channel", options=get_unique_values('Sales Channel'), key='p_channel')
        user_inputs['Manufacturer'] = st.selectbox("Manufacturer", options=get_unique_values('Manufacturer'), key='p_manu')

    # Prediction Button
    if st.button("Predict Customer Opinion", type="primary"):
        try:
            # 1. Prepare input for model
            final_input_df = prepare_input_for_prediction(user_inputs, feature_columns)
            
            # 2. Predict
            prediction_encoded = rfc.predict(final_input_df)
            
            # 3. Decode result
            predicted_opinion = le.inverse_transform(prediction_encoded)[0]
            
            st.success(f"### Predicted Customer Opinion: *{predicted_opinion}*")

        except Exception as e:
            st.error(f"Prediction Error: Could not process input. Ensure all fields are filled correctly. Error: {e}")