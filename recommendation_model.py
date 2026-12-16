
import pandas as pd
import numpy as np
import os
import joblib

from scipy.sparse import csr_matrix, save_npz
from sklearn.metrics.pairwise import cosine_similarity

print("Loading cleaned retail dataset...")

df = pd.read_csv("data/processed/cleaned_retail.csv")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/recommendations", exist_ok=True)

# -----------------------------------------
# 1. Prepare Customer-Product Data
# -----------------------------------------

print("\nPreparing customer-product interactions...")

df["ProductKey"] = (
    df["Description"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df = df[df["ProductKey"] != ""]

# Aggregate purchase quantities
purchase_data = (
    df.groupby(["Customer ID", "ProductKey"])["Quantity"]
    .sum()
    .reset_index()
)

# -----------------------------------------
# 2. Create Product and Customer Mappings
# -----------------------------------------

product_names = sorted(purchase_data["ProductKey"].unique())

customer_ids = sorted(purchase_data["Customer ID"].unique())

product_to_index = {
    product: index
    for index, product in enumerate(product_names)
}

customer_to_index = {
    customer: index
    for index, customer in enumerate(customer_ids)
}

# Display names
display_names = (
    df.groupby("ProductKey")["Description"]
    .first()
    .reindex(product_names)
    .tolist()
)

purchase_data["CustomerIndex"] = (
    purchase_data["Customer ID"].map(customer_to_index)
)

purchase_data["ProductIndex"] = (
    purchase_data["ProductKey"].map(product_to_index)
)

# -----------------------------------------
# 3. Create Sparse Customer-Product Matrix
# -----------------------------------------

print("\nCreating sparse purchase matrix...")

customer_product_matrix = csr_matrix(
    (
        purchase_data["Quantity"].values,
        (
            purchase_data["CustomerIndex"].values,
            purchase_data["ProductIndex"].values
        )
    ),
    shape=(len(customer_ids), len(product_names))
)

print("Customer-Product Matrix Shape:",
      customer_product_matrix.shape)

print("Non-zero Interactions:",
      customer_product_matrix.nnz)

# -----------------------------------------
# 4. Item-Based Collaborative Filtering
# -----------------------------------------

print("\nCalculating Item Similarity...")

item_user_matrix = customer_product_matrix.T.tocsr()

similarity_matrix = cosine_similarity(
    item_user_matrix,
    dense_output=False
)

print("Product Similarity Matrix Shape:",
      similarity_matrix.shape)

# -----------------------------------------
# 5. Recommendation Function
# -----------------------------------------

def get_recommendations(product_name, top_n=5):

    product_key = str(product_name).strip().upper()

    if product_key not in product_to_index:
        return []

    product_index = product_to_index[product_key]

    similarities = (
        similarity_matrix[product_index]
        .toarray()
        .ravel()
    )

    similarities[product_index] = 0

    top_indices = np.argsort(
        similarities
    )[::-1][:top_n]

    recommendations = []

    for index in top_indices:

        if similarities[index] <= 0:
            continue

        recommendations.append({
            "Product": display_names[index],
            "Similarity": round(
                float(similarities[index]), 4
            )
        })

    return recommendations

# -----------------------------------------
# 6. Test Recommendation System
# -----------------------------------------

test_product = display_names[0]

print("\nTest Product:", test_product)

recommendations = get_recommendations(test_product)

print("\nTop 5 Recommended Products:")

for item in recommendations:
    print(item)

# -----------------------------------------
# 7. Save Recommendation Model
# -----------------------------------------

save_npz(
    "models/product_similarity.npz",
    similarity_matrix
)

joblib.dump(
    {
        "product_names": product_names,
        "display_names": display_names,
        "product_to_index": product_to_index
    },
    "models/product_names.pkl"
)

# Save popular products for fallback
popular_products = (
    purchase_data.groupby("ProductKey")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(100)
    .index.tolist()
)

joblib.dump(
    popular_products,
    "models/popular_products.pkl"
)

print("\n================================")
print("RECOMMENDATION MODEL COMPLETED!")
print("================================")

print("Total Customers:", len(customer_ids))
print("Total Products:", len(product_names))
print("Total Interactions:", customer_product_matrix.nnz)

print("\nRecommendation model saved successfully!")
