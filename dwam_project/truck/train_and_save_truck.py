import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import numpy as np

# --- 1. CONFIGURATION ---
DATA_FILE = 'Truck_Sales_2025_Jan_Aug_Final.xlsx'
CLEANED_DATA_FILE = 'cleaned_truck_data.csv'
MODEL_FILE = 'truck_rf_model.joblib'
COLUMNS_FILE = 'truck_feature_columns.joblib'

# --- 2. DATA PREPROCESSING ---
print(f"Loading data from {DATA_FILE}...")
df = pd.read_excel(DATA_FILE, engine='openpyxl')

# --- Clean and Convert Features ---
df['Fuel_Efficiency_Value'] = df['Fuel_Efficiency'].str.replace(' kmpl', '', regex=False).astype(float)
df.drop('Fuel_Efficiency', axis=1, inplace=True)

df['Load_Capacity_Value'] = df['Load_Capacity'].str.replace('T', '', regex=False).astype(float)
df.drop('Load_Capacity', axis=1, inplace=True)

# --- Handle Missing Values ---
df['Price (INR)'].fillna(df['Price (INR)'].median(), inplace=True)
df['Fuel_Efficiency_Value'].fillna(df['Fuel_Efficiency_Value'].median(), inplace=True)
df['Engine_Type'].fillna(df['Engine_Type'].mode()[0], inplace=True)  # Impute categorical with Mode

# --- Create Target Variable (Market_Share_High) ---
median_share = df['Market_Share (%)'].median()
df['Market_Share_High'] = np.where(df['Market_Share (%)'] > median_share, 1, 0)

# Drop redundant or non-predictive columns
df.drop(['Vehicle_ID', 'Year', 'Market_Share (%)'], axis=1, inplace=True)

# Save cleaned data for the Streamlit app's retrieval functionality
df.to_csv(CLEANED_DATA_FILE, index=False)
print(f"Cleaned data saved to {CLEANED_DATA_FILE}")

# --- 3. MODEL TRAINING PREP ---
X = df.drop('Market_Share_High', axis=1)
y = df['Market_Share_High']

# Feature Engineering: One-Hot Encoding
X_encoded = pd.get_dummies(X, drop_first=True)

# Save the final list of feature columns
feature_columns = X_encoded.columns.tolist()
joblib.dump(feature_columns, COLUMNS_FILE)
print(f"Saved feature column names to {COLUMNS_FILE}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# --- 4. MODEL TRAINING ---
rfc = RandomForestClassifier(random_state=42)
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 15, None],
    'min_samples_leaf': [1, 2],
}

print("\n--- Starting Grid Search Cross-Validation ---")
grid_search = GridSearchCV(rfc, param_grid, cv=5, scoring='accuracy', verbose=1, n_jobs=-1)
grid_search.fit(X_train, y_train)
print("--- Grid Search Complete ---")

best_rfc = grid_search.best_estimator_
accuracy = best_rfc.score(X_test, y_test)

print(f"\nBest Hyperparameters: {grid_search.best_params_}")
print(f"Final Model Test Accuracy: {accuracy:.4f}")

# Save trained model
joblib.dump(best_rfc, MODEL_FILE)
print(f"Successfully saved the BEST model as {MODEL_FILE}")
