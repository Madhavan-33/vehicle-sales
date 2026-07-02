import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# --- 1. Load Data ---
file_name = "bike_2.xlsx"
df = pd.read_excel(file_name)

# --- 2. Cleaning ---

# Fill missing engine capacity (electric bikes)
df['Engine Capacity (cc)'] = df['Engine Capacity (cc)'].fillna(0)

# Drop high-cardinality column
df = df.drop(columns=['Model'])

# Separate features/target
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

# --- 3. Decision Tree (Depth Limited for Clear Visualization) ---
dt_classifier = DecisionTreeClassifier(
    random_state=42,
    max_depth=5,         # 👈 FIX: Makes tree readable & perfect in Thonny
    min_samples_leaf=2   # 👈 Keeps clean splits
)
dt_classifier.fit(X_train, y_train)

# Accuracy
train_accuracy = dt_classifier.score(X_train, y_train)
test_accuracy = dt_classifier.score(X_test, y_test)

print("-" * 60)
print(f"Training Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Class Encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
print("-" * 60)

# --- 4. Show Tree in Thonny ---
plt.figure(figsize=(28, 20))  # 👈 This size fits Thonny perfectly

plot_tree(
    dt_classifier,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree for Bike Dataset (max_depth=5)", fontsize=16)
plt.tight_layout()

plt.show()   # 👈 Shows the figure directly in Thonny
