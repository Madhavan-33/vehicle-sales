# ------------------------------------------------------
# Decision Tree Classifier Project (Optimized + Graphs)
# Wrapped inside get_car_decision_tree()
# ------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


def get_car_decision_tree():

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

    target_col = "Outcome"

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

    # --- Step 4: Handle missing / encode target ---
    if target_col not in df.columns:
        raise ValueError(f"❌ Column '{target_col}' not found!")

    if df[target_col].isna().sum() > 0:
        df = df.dropna(subset=[target_col])

    if df[target_col].dtype == object:
        le_outcome = LabelEncoder()
        df[target_col] = le_outcome.fit_transform(df[target_col].astype(str))
    else:
        le_outcome = None

    print(f"✅ Remaining rows after cleanup: {len(df)}")

    # --- Step 5: Prepare Features ---
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # --- Step 6: Split Dataset ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --- Step 7: Base Model ---
    dt = DecisionTreeClassifier(random_state=42)

    # --- Step 8: GridSearch Tuning ---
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
    best_model = grid_search.best_estimator_

    # --- Step 9: Train Final Model ---
    best_model.fit(X_train, y_train)

    # --- Step 10: Evaluate ---
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✔ Accuracy: {acc*100:.2f}%")

    # --- Step 11: Decision Tree FIGURE ---
    fig1 = plt.figure(figsize=(18, 10))
    plot_tree(
        best_model,
        feature_names=X.columns,
        class_names=[str(c) for c in np.unique(y)],
        filled=True,
        fontsize=9
    )
    plt.title("Decision Tree Visualization")

    # --- Step 12: Feature Importance FIGURE ---
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig2 = plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [X.columns[i] for i in indices],
               rotation=45, ha='right')
    plt.title("Car Feature Importance")
    plt.tight_layout()

    # --- RETURN everything for Streamlit ---
    return best_model, le_outcome, list(X.columns), fig1, fig2
