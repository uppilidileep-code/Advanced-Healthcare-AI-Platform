
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------
# 1. Load Healthcare Dataset
# --------------------------------

df = pd.read_csv("dataset/healthcare_records_100k.csv")

print("\n========== HEALTHCARE DATA ANALYSIS ==========\n")

# --------------------------------
# 2. Display First 5 Records
# --------------------------------

print("First 5 Records:")
print(df.head())

# --------------------------------
# 3. Dataset Information
# --------------------------------

print("\nDataset Information:")
print(df.info())

# --------------------------------
# 4. Dataset Shape
# --------------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nTotal Records:", df.shape[0])
print("Total Columns:", df.shape[1])

# --------------------------------
# 5. Statistical Summary
# --------------------------------

print("\nStatistical Summary:")
print(df.describe())

# --------------------------------
# 6. Check Missing Values
# --------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# --------------------------------
# 7. Check Duplicate Records
# --------------------------------

print("\nDuplicate Records:")
print(df.duplicated().sum())

# --------------------------------
# 8. Health Risk Distribution
# --------------------------------

print("\nHealth Risk Distribution:")
print(df["Health_Risk"].value_counts())

print("\nHealth Risk Percentage:")
print(df["Health_Risk"].value_counts(normalize=True) * 100)

# --------------------------------
# 9. Age Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=20,
    kde=True
)

plt.title("Patient Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# --------------------------------
# 10. BMI Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="BMI",
    bins=30,
    kde=True
)

plt.title("Patient BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# --------------------------------
# 11. Health Risk Count Plot
# --------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Health_Risk"
)

plt.title("Health Risk Distribution")
plt.xlabel("Health Risk (0 = Lower, 1 = Elevated)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.show()

# --------------------------------
# 12. Gender Distribution
# --------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Gender"
)

plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# --------------------------------
# 13. Blood Sugar Distribution
# --------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Blood_Sugar",
    bins=30,
    kde=True
)

plt.title("Blood Sugar Distribution")
plt.xlabel("Blood Sugar")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# --------------------------------
# 14. Age vs Health Risk
# --------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Health_Risk",
    y="Age"
)

plt.title("Age vs Health Risk Label")
plt.xlabel("Health Risk")
plt.ylabel("Age")

plt.tight_layout()
plt.show()

# --------------------------------
# 15. BMI vs Health Risk
# --------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Health_Risk",
    y="BMI"
)

plt.title("BMI vs Health Risk Label")
plt.xlabel("Health Risk")
plt.ylabel("BMI")

plt.tight_layout()
plt.show()

# --------------------------------
# 16. Correlation Heatmap
# --------------------------------

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Healthcare Data Correlation Heatmap")

plt.tight_layout()
plt.show()

# --------------------------------
# 17. Final Result
# --------------------------------

print("\n========== ANALYSIS COMPLETED ==========")

print("Total Healthcare Records:", len(df))

print("Total Features:", len(df.columns))

print("Missing Values:", df.isnull().sum().sum())

print("Duplicate Records:", df.duplicated().sum())

print("\nHealthcare Data Analysis Completed Successfully!")
