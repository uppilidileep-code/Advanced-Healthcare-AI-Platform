
import pandas as pd
import joblib

# Step 1: Load trained model
model = joblib.load("models/health_risk_model.pkl")

print("Healthcare AI Model Loaded Successfully!")

# Step 2: Enter sample patient information
patient_data = {
    "Age": 55,
    "Height_cm": 170,
    "Weight_kg": 85,
    "Blood_Pressure": 145,
    "Heart_Rate": 90,
    "Blood_Sugar": 160,
    "Cholesterol": 220,
    "Smoking": 1,
    "Family_History": 1,
    "BMI": 85 / ((170 / 100) ** 2),
    "Gender_Male": 1
}

# Step 3: Convert information into DataFrame
patient_df = pd.DataFrame([patient_data])

# Step 4: Predict health risk
prediction = model.predict(patient_df)

# Step 5: Display result
print("\n========== HEALTHCARE AI RESULT ==========")

if prediction[0] == 1:
    print("Predicted Category: Higher Health Risk")
else:
    print("Predicted Category: Lower Health Risk")

print("\nPrediction completed!")
print("Note: This is an experimental prediction, not a medical diagnosis.")
