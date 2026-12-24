
import pandas as pd
import numpy as np

# Step 1: Load Dataset
df = pd.read_csv("dataset/customer_data.csv")

# Step 2: Display first 5 records
print("First 5 Records:")
print(df.head())

# Step 3: Dataset Information
print("\nDataset Information:")
print(df.info())

# Step 4: Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Step 5: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Check Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Step 7: Check Column Data Types
print("\nData Types:")
print(df.dtypes)

# Step 8: Remove Duplicate Records
df = df.drop_duplicates()

# Step 9: Remove Unnecessary Column
df = df.drop(columns=["customerID"])

# Step 10: Convert TotalCharges into Numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Step 11: Handle Missing Values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Step 12: Save Cleaned Dataset
df.to_csv("dataset/cleaned_customer_data.csv", index=False)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
