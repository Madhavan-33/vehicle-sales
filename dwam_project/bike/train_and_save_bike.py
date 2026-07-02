import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from sklearn.metrics import accuracy_score

# --- 1. CONFIGURATION ---
DATA_FILE = 'bike_2.csv'
MODEL_FILE = 'random_forest_model.joblib'
ENCODER_FILE = 'label_encoder.joblib'
COLUMNS_FILE = 'feature_columns.joblib'

# --- 2. DATA PREPROCESSING AND TRAINING ---
print(f"Loading data from {DATA_FILE}...")
df = pd.read_csv(DATA_FILE)

# Data Cleaning
# Impute missing 'Engine Capacity (cc)' with the median
df['Engine Capacity (cc)'].fillna(df['Engine Capacity (cc)'].median(), inplace=True)
# Drop 'Model' as it's not useful for training due to high cardinality
df.drop('Model', axis=1, inplace=True)

# Separate features (X) and target (y)
X = df.drop('Customer Opinion', axis=1)
y = df['Customer Opinion']

# Feature Engineering: One-Hot Encoding
X_encoded = pd.get_dummies(X, drop_first=True)

# Save the final list of feature columns (CRUCIAL for Streamlit input alignment)
feature_columns = X_encoded.columns.tolist()
joblib.dump(feature_columns, COLUMNS_FILE)
print(f"Saved feature column names to {COLUMNS_FILE}")

# Encode Target Variable
le = LabelEncoder()
y_encoded = le.fit_transform(y)
joblib.dump(le, ENCODER_FILE)
print(f"Saved LabelEncoder to {ENCODER_FILE}")

# Data Split (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Initialize and Train Random Forest Classifier (Optimized for Accuracy)
print("Training Random Forest Classifier with enhanced parameters...")
# Using strong parameters for better accuracy
rfc = RandomForestClassifier(
    n_estimators=300,        # More trees usually means higher accuracy
    max_depth=20,            # Reasonable depth limit
    min_samples_leaf=2,
    random_state=42, 
    n_jobs=-1
)
rfc.fit(X_train, y_train)
print("Training complete.")

# --- 3. EVALUATION AND SAVING ---
accuracy = rfc.score(X_test, y_test)
print(f"\nModel Test Accuracy: {accuracy:.4f}")

# Save the trained model
joblib.dump(rfc, MODEL_FILE)
print(f"Successfully saved the model as {MODEL_FILE}")