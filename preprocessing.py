
import pandas as pd
import os

print("Loading dataset...")

file_path = "data/online+retail+ii/online_retail_II.xlsx"

# Load both Excel sheets
excel = pd.ExcelFile(file_path)

df = pd.concat(
    [pd.read_excel(file_path, sheet_name=s)
     for s in excel.sheet_names],
    ignore_index=True
)

print("Original Dataset Shape:", df.shape)

# Standardize column names
df.columns = df.columns.str.strip()

# Remove missing Customer IDs
df = df.dropna(subset=["Customer ID"])

# Remove missing product descriptions
df = df.dropna(subset=["Description"])

# Remove cancelled invoices
df = df[
    ~df["Invoice"].astype(str).str.startswith("C")
]

# Remove invalid quantities
df = df[df["Quantity"] > 0]

# Remove invalid prices
df = df[df["Price"] > 0]

# Remove duplicate records
df = df.drop_duplicates()

# Convert data types
df["Customer ID"] = df["Customer ID"].astype(int)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create total amount
df["TotalAmount"] = df["Quantity"] * df["Price"]

# Reset index
df = df.reset_index(drop=True)

# Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/cleaned_retail.csv",
    index=False
)

print("\nDATA CLEANING COMPLETED!")
print("Cleaned Dataset Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nDataset Information:")
print(df.info())

print("\nFirst 5 Cleaned Records:")
print(df.head())

print("\nTotal Revenue:", df["TotalAmount"].sum())

print("\nCleaned dataset saved successfully!")
