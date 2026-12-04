# Step 2: Load and verify dataset

import pandas as pd

# Load dataset
cancer = pd.read_csv("data/Cancer.csv")

# Display first five records
print("First Five Records:")
print(cancer.head())

# Display dataset shape
print("\nDataset Shape:")
print(cancer.shape)

# Display column names
print("\nDataset Columns:")
print(cancer.columns.tolist())

# Display missing values
print("\nMissing Values:")
print(cancer.isnull().sum())