import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

df = pd.read_csv("bike_2.csv")

X = df.drop(columns='Customer Opinion')
Y = df['Customer Opinion']

# One-hot encode categorical variables
X_encoded = pd.get_dummies(X)

# Impute missing values
imputer = SimpleImputer(strategy='most_frequent')
X_imputed = imputer.fit_transform(X_encoded)

# Convert back to DataFrame for convenience
X_imputed = pd.DataFrame(X_imputed, columns=X_encoded.columns)

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X_imputed, Y, test_size=0.2, stratify=Y, random_state=1
)

# Scale features (important for Logistic Regression stability)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression with more iterations and solver='saga' (robust)
model = LogisticRegression(max_iter=5000, solver='saga')
model.fit(X_train_scaled, Y_train)

# Training accuracy
train_preds = model.predict(X_train_scaled)
print("Training Accuracy:", accuracy_score(Y_train, train_preds))

# Test accuracy
test_preds = model.predict(X_test_scaled)
print("Test Accuracy:", accuracy_score(Y_test, test_preds))