import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

def get_bike_decision_tree():

    # --- 1. Load Data ---
    file_name = "bike_2.xlsx"
    df = pd.read_excel(file_name)

    # --- 2. Cleaning ---
    df['Engine Capacity (cc)'] = df['Engine Capacity (cc)'].fillna(0)

    # Drop high-cardinality column
    df = df.drop(columns=['Model'])

    # Separate features / target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_.tolist()

    # One-hot encode features
    X_encoded = pd.get_dummies(X, drop_first=True)
    feature_names = X_encoded.columns.tolist()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.2, random_state=42
    )

    # --- 3. Decision Tree (depth-limited for visibility) ---
    dt_classifier = DecisionTreeClassifier(
        random_state=42,
        max_depth=4,         # 🔥 Reduced depth for PERFECT visibility
        min_samples_leaf=2
    )
    dt_classifier.fit(X_train, y_train)

    # --- 4. Decision Tree Figure (HIGH DPI + Bigger Size) ---
    fig1 = plt.figure(figsize=(36, 26), dpi=180)   # 👈 CRYSTAL CLEAR OUTPUT

    plot_tree(
        dt_classifier,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=12       # 🔥 Larger font for readability
    )

    plt.title("Decision Tree for Bike Dataset (max_depth=4)", fontsize=18)
    plt.tight_layout()

    # Return 5 values (Streamlit requirement)
    return dt_classifier, le, feature_names, fig1, None
