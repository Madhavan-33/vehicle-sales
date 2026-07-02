# ------------------------------------------------------
# Decision Tree Classifier Project (Optimized + Graphs)
# ------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# --- Step 1: Load Dataset ---
df = pd.read_excel(r"D:\dwam_project\car\car-2.xlsx")

print("✅ Dataset loaded successfully!")
print(f"📊 Total rows: {len(df)}, Columns: {len(df.columns)}")

# --- Step 2: Clean numeric values (skip target column) ---
def extract_numeric(val):
    if isinstance(val, str):
        val = val.replace('km/l', '').replace('km/h', '').replace('L', '') \
                 .replace('₹', '').replace(',', '')
        parts = val.split('-')
        try:
            nums = [float(p) for p in parts if p.strip() != '']
            return np.mean(nums) if nums else np.nan
        except:
            return np.nan
    else:
        return val

target_col = "Outcome"  # ✅ Make sure this matches exactly with your Excel column name

# Apply numeric cleaning to all columns except the target
for col in df.columns:
    if df[col].dtype == object and col != target_col:
        try:
            df[col] = df[col].apply(extract_numeric)
        except Exception as e:
            print(f"⚠️ Skipped column {col}: {e}")

# --- Step 3: Encode categorical columns (excluding target) ---
le_dict = {}
for col in df.columns:
    if df[col].dtype == object and col != target_col:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

# --- Step 4: Handle missing or non-numeric target values ---
if target_col not in df.columns:
    raise ValueError(f"❌ Column '{target_col}' not found in Excel! Check exact spelling.")

print(f"\nBefore dropping nulls, Outcome non-null count: {df[target_col].notna().sum()}")

# Drop rows where target is missing
if df[target_col].isna().sum() > 0:
    print(f"⚠️ Found {df[target_col].isna().sum()} missing values in '{target_col}'. Dropping them.")
    df = df.dropna(subset=[target_col])

# Encode target if it's categorical
if df[target_col].dtype == object:
    le_outcome = LabelEncoder()
    df[target_col] = le_outcome.fit_transform(df[target_col].astype(str))
    print("✅ Target column encoded successfully.")

print(f"✅ Remaining rows after cleanup: {len(df)}")

# --- Step 5: Prepare Features and Target ---
X = df.drop(columns=[target_col])
y = df[target_col]

if len(df) < 5:
    raise ValueError("❌ Not enough valid samples remaining after cleanup for training.")

# --- Step 6: Split Dataset ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"✅ Train set size: {len(X_train)}, Test set size: {len(X_test)}")

# --- Step 7: Initialize Base Decision Tree ---
dt = DecisionTreeClassifier(random_state=42)

# --- Step 8: Hyperparameter Tuning ---
param_grid = {
    'criterion': ['gini', 'entropy', 'log_loss'],
    'max_depth': [None, 5, 10, 15, 20],
    'min_samples_split': [2, 3, 4, 5, 6],
    'min_samples_leaf': [1, 2, 3, 4]
}

grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\n🔥 Best Parameters Found by GridSearchCV:")
print(grid_search.best_params_)

best_model = grid_search.best_estimator_

# --- Step 9: Train the Optimized Model ---
best_model.fit(X_train, y_train)

# --- Step 10: Evaluate Model ---
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ Highest Model Accuracy: {acc*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# --- Step 11: Visualize Optimized Decision Tree ---
plt.figure(figsize=(18, 10))
plot_tree(best_model, feature_names=X.columns, class_names=[str(c) for c in np.unique(y)],
          filled=True, fontsize=9)
plt.title("Decision Tree Visualization", fontsize=10)
plt.show()

# --- Step 12: Feature Importance Visualization ---
importances = best_model.feature_importances_
indices = np.argsort(importances)[::-1]
features = X.columns

plt.figure(figsize=(10, 6))
plt.bar(range(len(importances)), importances[indices], align='center')
plt.xticks(range(len(importances)), [features[i] for i in indices], rotation=45, ha='right')
plt.title("Feature Importance - Factors Influencing Outcome")
plt.xlabel("Car Features")
plt.ylabel("Importance Score")
plt.tight_layout()
plt.show()

# --- Step 13: Save Predictions ---
df["Predicted_Outcome"] = best_model.predict(X)
df.to_excel("car_decision_tree_final_predictions.xlsx", index=False)
print("\n📁 File 'car_decision_tree_final_predictions.xlsx' created successfully with predictions.")
