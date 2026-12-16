
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------
# 1. Load cleaned dataset
# --------------------------------

print("Loading cleaned dataset...")

df = pd.read_csv(
    "data/processed/cleaned_retail.csv",
    parse_dates=["InvoiceDate"]
)

# Create output folder
os.makedirs("outputs/eda", exist_ok=True)

sns.set_theme(style="whitegrid")

print("Dataset Shape:", df.shape)

# --------------------------------
# 2. Basic Statistical Analysis
# --------------------------------

print("\n========== DATASET SUMMARY ==========")

print("Total Customers:", df["Customer ID"].nunique())
print("Total Products:", df["Description"].nunique())
print("Total Invoices:", df["Invoice"].nunique())
print("Total Countries:", df["Country"].nunique())
print("Total Revenue:", round(df["TotalAmount"].sum(), 2))

# --------------------------------
# 3. Top 10 Countries by Transactions
# --------------------------------

country_sales = (
    df.groupby("Country")["Invoice"]
    .nunique()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))
country_sales.sort_values().plot(kind="barh")
plt.title("Top 10 Countries by Number of Transactions")
plt.xlabel("Number of Transactions")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("outputs/eda/top_countries.png", dpi=300)
plt.close()

# --------------------------------
# 4. Top 10 Selling Products
# --------------------------------

top_products = (
    df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))
top_products.sort_values().plot(kind="barh")
plt.title("Top 10 Best-Selling Products")
plt.xlabel("Total Quantity Sold")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("outputs/eda/top_products.png", dpi=300)
plt.close()

# --------------------------------
# 5. Monthly Revenue Trend
# --------------------------------

df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_revenue = (
    df.groupby("Month")["TotalAmount"]
    .sum()
)

plt.figure(figsize=(14, 6))
monthly_revenue.plot(marker="o")
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/eda/monthly_revenue.png", dpi=300)
plt.close()

# --------------------------------
# 6. Transaction Revenue Distribution
# --------------------------------

invoice_revenue = df.groupby("Invoice")["TotalAmount"].sum()

plt.figure(figsize=(10, 6))
sns.histplot(
    invoice_revenue,
    bins=50,
    kde=True
)
plt.title("Transaction Revenue Distribution")
plt.xlabel("Invoice Revenue")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/eda/revenue_distribution.png", dpi=300)
plt.close()

# --------------------------------
# 7. Customer Spending Distribution
# --------------------------------

customer_spending = (
    df.groupby("Customer ID")["TotalAmount"]
    .sum()
)

plt.figure(figsize=(10, 6))
sns.histplot(
    customer_spending,
    bins=50,
    kde=True
)
plt.title("Customer Spending Distribution")
plt.xlabel("Total Customer Spending")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("outputs/eda/customer_spending.png", dpi=300)
plt.close()

# --------------------------------
# 8. Monthly Transaction Volume
# --------------------------------

monthly_transactions = (
    df.groupby("Month")["Invoice"]
    .nunique()
)

plt.figure(figsize=(14, 6))
monthly_transactions.plot(kind="bar")
plt.title("Monthly Transaction Volume")
plt.xlabel("Month")
plt.ylabel("Number of Invoices")
plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig("outputs/eda/monthly_transactions.png", dpi=300)
plt.close()

# --------------------------------
# 9. Final Summary
# --------------------------------

print("\n========== EDA COMPLETED ==========")

print("\nTop 5 Countries:")
print(country_sales.head())

print("\nTop 5 Products:")
print(top_products.head())

print("\nTop 5 Revenue Months:")
print(monthly_revenue.sort_values(ascending=False).head())

print("\nEDA charts saved successfully!")
print("Location: outputs/eda/")
