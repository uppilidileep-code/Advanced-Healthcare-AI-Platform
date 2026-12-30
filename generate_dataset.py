
import pandas as pd
import numpy as np
import os

# Generate 100,000 patient records
TOTAL_RECORDS = 100000

np.random.seed(42)

# Create patient information
data = {
    "Patient_ID": range(100001, 100001 + TOTAL_RECORDS),

    "Age": np.random.randint(18, 85, TOTAL_RECORDS),

    "Gender": np.random.choice(
        ["Male", "Female"],
        TOTAL_RECORDS
    ),

    "Height_cm": np.random.randint(145, 195, TOTAL_RECORDS),

    "Weight_kg": np.random.randint(40, 120, TOTAL_RECORDS),

    "Blood_Pressure": np.random.randint(90, 180, TOTAL_RECORDS),

    "Heart_Rate": np.random.randint(55, 120, TOTAL_RECORDS),

    "Blood_Sugar": np.random.randint(70, 250, TOTAL_RECORDS),

    "Cholesterol": np.random.randint(120, 300, TOTAL_RECORDS),

    "Smoking": np.random.choice(
        [0, 1],
        TOTAL_RECORDS
    ),

    "Family_History": np.random.choice(
        [0, 1],
        TOTAL_RECORDS
    )
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# Calculate BMI
df["BMI"] = (
    df["Weight_kg"] /
    (df["Height_cm"] / 100) ** 2
).round(2)

# Create an illustrative synthetic risk label
risk_score = (
    (df["Age"] > 50).astype(int)
    + (df["BMI"] >= 30).astype(int)
    + (df["Blood_Sugar"] >= 140).astype(int)
    + (df["Blood_Pressure"] >= 140).astype(int)
    + df["Smoking"]
    + df["Family_History"]
)

df["Health_Risk"] = np.where(
    risk_score >= 3, 1, 0
)

# Create dataset folder if missing
os.makedirs("dataset", exist_ok=True)

# Save dataset
file_path = "dataset/healthcare_records_100k.csv"

df.to_csv(file_path, index=False)

print("Healthcare Dataset Created Successfully!")

print("Total Records:", len(df))

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset saved at:", file_path)
