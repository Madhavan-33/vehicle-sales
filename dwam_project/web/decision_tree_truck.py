import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

def get_truck_decision_tree(file_name="truck_sales.xlsx"):

    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    from sklearn.preprocessing import LabelEncoder
    import matplotlib.pyplot as plt
    import numpy as np

    # --- 1. Load Data ---
    df = pd.read_excel(file_name)

    # --- 2. Cleaning ---
    if 'Fuel_Efficiency' in df.columns:
        df['Fuel_Efficiency_Num'] = pd.to_numeric(
            df['Fuel_Efficiency'].astype(str).str.replace(' kmpl', '', regex=False),
            errors='coerce'
        )
    else:
        df['Fuel_Efficiency_Num'] = np.nan

    if 'Load_Capacity' in df.columns:
        df['Load_Capacity_Num'] = pd.to_numeric(
            df['Load_Capacity'].astype(str).str.replace('T', '', regex=False),
            errors='coerce'
        )
    else:
        df['Load_Capacity_Num'] = np.nan

    df['Price (INR)'] = pd.to_numeric(df['Price (INR)'], errors='coerce').fillna(df['Price (INR)'].median())
    df['Fuel_Efficiency_Num'] = df['Fuel_Efficiency_Num'].fillna(df['Fuel_Efficiency_Num'].median())
    df['Load_Capacity_Num'] = df['Load_Capacity_Num'].fillna(df['Load_Capacity_Num'].median())

    if 'Engine_Type' in df.columns:
        df['Engine_Type'] = df['Engine_Type'].fillna(df['Engine_Type'].mode()[0])
    else:
        df['Engine_Type'] = "Unknown"

    drop_cols = [
        'Vehicle_ID', 'Year', 'Model', 'Variant/Trim',
        'Fuel_Efficiency', 'Load_Capacity',
        'Sales_Month', 'Sales_Quarter'
    ]
    df = df.drop(columns=drop_cols, errors='ignore')

    if 'Outcome' not in df.columns:
        raise ValueError("Column 'Outcome' not found in truck dataset.")

    df = df.dropna(subset=['Outcome'])

    X = df.drop(columns=['Outcome'])
    y = df['Outcome']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_encoded = pd.get_dummies(X, drop_first=True)
    feature_names = X_encoded.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    model = DecisionTreeClassifier(random_state=42, max_depth=5)
    model.fit(X_train, y_train)

    # --- HIGH QUALITY TREE GRAPH ---
    fig1 = plt.figure(figsize=(40, 28), dpi=200)   # 🔥 Super sharp & big

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=le.classes_.tolist(),
        filled=True,
        rounded=True,
        fontsize=14,    # 🔥 Larger text
        proportion=True # 🔥 Better spacing in tree
    )

    plt.title("Decision Tree for Truck Dataset (max_depth=5)", fontsize=22, weight="bold")
    plt.tight_layout()

    return model, le, feature_names, fig1, None
