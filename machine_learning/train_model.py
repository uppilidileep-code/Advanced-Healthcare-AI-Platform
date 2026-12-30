
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Step 1: Load dataset
df = pd.read_csv("dataset/healthcare_records_100k.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Step 2: Separate input features and target
X = df.drop(columns=["Patient_ID", "Health_Risk"])
y = df["Health_Risk"]

# Step 3: Convert Gender into numeric values
X = pd.get_dummies(X, columns=["Gender"], drop_first=True)

# Step 4: Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 5: Create Logistic Regression model
logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# Step 6: Train Logistic Regression
logistic_model.fit(X_train, y_train)

# Step 7: Make predictions
logistic_predictions = logistic_model.predict(X_test)

# Step 8: Evaluate Logistic Regression
print("\n===== LOGISTIC REGRESSION =====")

print(
    "Accuracy:",
    accuracy_score(y_test, logistic_predictions)
)

print("\nClassification Report:")
print(classification_report(y_test, logistic_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, logistic_predictions))

# Step 9: Create Random Forest model
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Step 10: Train Random Forest
random_forest_model.fit(X_train, y_train)

# Step 11: Make predictions
rf_predictions = random_forest_model.predict(X_test)

# Step 12: Evaluate Random Forest
print("\n===== RANDOM FOREST =====")

print(
    "Accuracy:",
    accuracy_score(y_test, rf_predictions)
)

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))

# Step 13: Save the better model based on test accuracy
logistic_accuracy = accuracy_score(y_test, logistic_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)

if rf_accuracy > logistic_accuracy:
    best_model = random_forest_model
    model_name = "Random Forest"
else:
    best_model = logistic_model
    model_name = "Logistic Regression"

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/health_risk_model.pkl")

print("\nBest Model:", model_name)
print("Model Saved Successfully!")
