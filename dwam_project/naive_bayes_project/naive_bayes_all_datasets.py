# naive_bayes_imputed_outcome.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer

sns.set()  # prettier plots

def preprocess_and_run(path, target_column="Outcome", title_name=None):
    print("\n" + "="*60)
    print(f" Running Naive Bayes for: {path}")
    print("="*60 + "\n")

    df = pd.read_excel(path)
    print(f"Loaded {path} — shape: {df.shape}")
    print("Columns:", list(df.columns))
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found. Available columns: {list(df.columns)}")

    # Drop rows with missing target
    n_before = len(df)
    df = df.dropna(subset=[target_column])
    n_after = len(df)
    if n_after < n_before:
        print(f"Dropped {n_before - n_after} rows with missing target '{target_column}'")

    # Separate target
    y = df[target_column].astype(str).fillna("<<MISSING>>")

    # Determine categorical vs numeric candidate columns (exclude target)
    feature_cols = [c for c in df.columns if c != target_column]
    cat_cols = df[feature_cols].select_dtypes(include=['object', 'category']).columns.tolist()
    # We'll try to coerce the remaining columns to numeric
    num_candidate_cols = [c for c in feature_cols if c not in cat_cols]

    # Try to coerce candidate numeric columns to numeric (invalid => NaN)
    for c in num_candidate_cols:
        coerced = pd.to_numeric(df[c], errors='coerce')
        # If coercion produced many NaNs but original had many non-numeric strings (like '5.25L - 9.90L'),
        # we still keep it as numeric with NaNs so imputer can fill. This is safer than leaving strings.
        df[c] = coerced

    # Now update final lists (some originally numeric might now be all-NaN; treat such as numeric)
    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    print(f"Numeric feature columns detected: {num_cols}")
    print(f"Categorical feature columns detected: {cat_cols}")

    # Impute numeric columns (mean)
    if len(num_cols) > 0:
        num_imputer = SimpleImputer(strategy='mean')
        df[num_cols] = num_imputer.fit_transform(df[num_cols])

    # For categorical columns: fill missing then LabelEncode
    label_encoders = {}
    for c in cat_cols:
        df[c] = df[c].astype(str).fillna("<<MISSING>>")
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c])
        label_encoders[c] = le

    # Convert target to numeric labels
    target_le = LabelEncoder()
    y_encoded = target_le.fit_transform(y)

    # Final feature matrix
    X = df[feature_cols].copy()

    # Check for any remaining NaNs
    if X.isnull().any().any():
        # If still NaNs (rare), impute remaining numeric NaNs with mean
        print("Warning: found remaining NaNs in features after preprocessing; imputing with mean.")
        X = pd.DataFrame(SimpleImputer(strategy='mean').fit_transform(X), columns=X.columns)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)

    # Train GaussianNB
    model = GaussianNB()
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=target_le.classes_))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_le.classes_, yticklabels=target_le.classes_)
    plt.title(f"Confusion Matrix - {title_name or path}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    return acc

if __name__ == "__main__":
    # Update these paths if needed
    paths = [
        "truck_sales.xlsx",
        "car-2.xlsx",
        "bike_2.xlsx"
    ]
    target = "Outcome"   # I set Outcome as target per your request

    accuracies = []
    labels = []
    for p in paths:
        try:
            acc = preprocess_and_run(p, target_column=target, title_name=p)
            accuracies.append(acc)
            labels.append(p)
        except Exception as e:
            print(f"ERROR processing {p}: {e}")
            accuracies.append(None)
            labels.append(p)

    # Plot accuracy comparison (only show bars for succeeded datasets)
    plt.figure(figsize=(8, 5))
    xs = []
    ys = []
    names = []
    for name, a in zip(labels, accuracies):
        if a is not None:
            names.append(name)
            ys.append(a)
        else:
            names.append(name)
            ys.append(0.0)  # show zero for failed runs

    bars = plt.bar(names, ys)
    plt.ylim(0, 1)
    plt.title("Naive Bayes Accuracy Comparison (Target = 'Outcome')")
    plt.xlabel("Dataset")
    plt.ylabel("Accuracy")

    # annotate bars with value or 'ERR'
    for rect, a in zip(bars, accuracies):
        h = rect.get_height()
        if a is None:
            plt.text(rect.get_x() + rect.get_width()/2., 0.02, "ERR", ha='center', va='bottom', color='red', fontweight='bold')
        else:
            plt.text(rect.get_x() + rect.get_width()/2., h + 0.02, f"{a:.2f}", ha='center', va='bottom')

    plt.tight_layout()
    plt.show()