import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# --- 1. Load Data ---
file_name = "truck_sales.xlsx"
df = pd.read_excel(file_name)

# --- 2. Data Cleaning & Preprocessing ---

# Convert unit columns to numeric
df['Fuel_Efficiency_Num'] = pd.to_numeric(
    df['Fuel_Efficiency'].str.replace(' kmpl', '', regex=False),
    errors='coerce'
)

df['Load_Capacity_Num'] = pd.to_numeric(
    df['Load_Capacity'].str.replace('T', '', regex=False),
    errors='coerce'
)

# Fix chained-assignment warnings by using safe syntax
df['Price (INR)'] = df['Price (INR)'].fillna(df['Price (INR)'].median())
df['Fuel_Efficiency_Num'] = df['Fuel_Efficiency_Num'].fillna(df['Fuel_Efficiency_Num'].median())
df['Engine_Type'] = df['Engine_Type'].fillna(df['Engine_Type'].mode()[0])

# Drop unused columns
columns_to_drop = [
    'Vehicle_ID', 'Year', 'Model', 'Variant/Trim',
    'Fuel_Efficiency', 'Load_Capacity',
    'Sales_Month', 'Sales_Quarter'
]
df = df.drop(columns=columns_to_drop)

# Separate features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
class_names = le.classes_.tolist()

# One-hot encode categorical features
X_encoded = pd.get_dummies(X, drop_first=True)
feature_names = X_encoded.columns.tolist()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.2, random_state=42
)

# --- 3. Train Decision Tree ---
dt_classifier = DecisionTreeClassifier(random_state=42, max_depth=5)
dt_classifier.fit(X_train, y_train)

# Evaluate accuracy
y_pred = dt_classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("-" * 50)
print(f"Decision Tree Test Accuracy (max_depth=5): {accuracy:.4f}")
print(f"Class Encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
print("-" * 50)

# --- 4. Show Tree in Thonny ---
plt.figure(figsize=(30, 20))

plot_tree(
    dt_classifier,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=10
)

plt.title("Decision Tree Visualization (Max Depth = 5)", fontsize=16)

# Show graph directly in Thonny window
plt.show()
