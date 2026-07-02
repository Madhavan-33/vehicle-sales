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

def show_naive_bayes(path, target_column="Outcome", title_name=None):
    """
    Runs Naive Bayes classification on the dataset at 'path' and returns:
    - accuracy
    - confusion matrix figure
    - truck accuracy figure (only for truck dataset, else None)
    """
    title_name = title_name or path
    print("\n" + "="*60)
    print(f" Running Naive Bayes for: {title_name}")
    print("="*60 + "\n")

    # Load dataset
    df = pd.read_excel(path)
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found. Available columns: {list(df.columns)}")

    # Drop missing target rows
    df = df.dropna(subset=[target_column])

    # Separate target
    y = df[target_column].astype(str).fillna("<<MISSING>>")

    # Detect numeric vs categorical features
    feature_cols = [c for c in df.columns if c != target_column]
    cat_cols = df[feature_cols].select_dtypes(include=['object', 'category']).columns.tolist()
    num_candidate_cols = [c for c in feature_cols if c not in cat_cols]

    # Coerce numeric candidates to numeric
    for c in num_candidate_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # Update numeric/categorical lists
    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    # Impute numeric columns
    if len(num_cols) > 0:
        df[num_cols] = SimpleImputer(strategy='mean').fit_transform(df[num_cols])

    # Encode categorical columns
    for c in cat_cols:
        df[c] = df[c].astype(str).fillna("<<MISSING>>")
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c])

    # Encode target
    target_le = LabelEncoder()
    y_encoded = target_le.fit_transform(y)

    # Final feature matrix
    X = df[feature_cols].copy()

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

    # -------------------
    # Confusion Matrix Figure
    # -------------------
    fig_cm, ax = plt.subplots(figsize=(6, 4))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_le.classes_, yticklabels=target_le.classes_, ax=ax)
    ax.set_title(f"Confusion Matrix - {title_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()

    # -------------------
    # Truck accuracy figure (only for truck)
    # -------------------
    fig_acc = None
    if "truck" in path.lower():
        fig_acc, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar([title_name], [acc], color="skyblue")
        ax2.set_ylim(0, 1)
        ax2.set_title("Naive Bayes Accuracy - Truck Dataset")
        ax2.set_ylabel("Accuracy")
        ax2.bar_label(ax2.containers[0], fmt="%.2f")
        plt.tight_layout()

    return acc, fig_cm, fig_acc


if __name__ == "__main__":
    paths = ["truck_sales.xlsx", "car-2.xlsx", "bike_2.xlsx"]
    target = "Outcome"

    accuracies = []
    labels = []

    for p in paths:
        try:
            acc, fig_cm, fig_acc = show_naive_bayes(p, target_column=target, title_name=p)
            accuracies.append(acc)
            labels.append(p)
            plt.show()  # show confusion matrix
            if fig_acc:
                plt.show()  # show truck accuracy bar
        except Exception as e:
            print(f"ERROR processing {p}: {e}")
            accuracies.append(None)
            labels.append(p)
