import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import load_npz

# Load saved recommendation model
with open("models/product_names.pkl", "rb") as file:
    product_data = pickle.load(file)

similarity = load_npz("models/product_similarity.npz")

# Get product names
product_names = product_data["display_names"]

# Select 20 products with highest similarity connections
similarity_scores = np.asarray(similarity.sum(axis=1)).ravel()
top_indices = np.argsort(similarity_scores)[-20:][::-1]

# Extract similarity values for selected products
heatmap_data = similarity[top_indices][:, top_indices].toarray()

# Get corresponding names
labels = [str(product_names[i])[:25] for i in top_indices]

# Create output folder
os.makedirs("outputs/recommendations", exist_ok=True)

# Generate heatmap
plt.figure(figsize=(16, 12))

plt.imshow(
    heatmap_data,
    cmap="YlGnBu",
    interpolation="nearest",
    aspect="auto"
)

plt.colorbar(label="Cosine Similarity")

plt.xticks(
    range(len(labels)),
    labels,
    rotation=90,
    fontsize=8
)

plt.yticks(
    range(len(labels)),
    labels,
    fontsize=8
)

plt.title(
    "Product Similarity Heatmap – Item-Based Collaborative Filtering",
    fontsize=15,
    fontweight="bold",
    pad=20
)

plt.xlabel("Products")
plt.ylabel("Products")

plt.tight_layout()

plt.savefig(
    "outputs/recommendations/product_similarity_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Product Similarity Heatmap generated successfully!")
print("Saved: outputs/recommendations/product_similarity_heatmap.png")