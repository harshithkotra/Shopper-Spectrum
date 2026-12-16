
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -----------------------------------------
# 1. Load Cleaned Dataset
# -----------------------------------------

print("Loading cleaned dataset...")

df = pd.read_csv(
    "data/processed/cleaned_retail.csv",
    parse_dates=["InvoiceDate"]
)

# Create model output directory
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/rfm", exist_ok=True)

# -----------------------------------------
# 2. Calculate RFM Features
# -----------------------------------------

print("\nCalculating RFM values...")

reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("Customer ID").agg(
    Recency=("InvoiceDate",
             lambda x: (reference_date - x.max()).days),

    Frequency=("Invoice",
               "nunique"),

    Monetary=("TotalAmount",
              "sum")
).reset_index()

print("\nRFM Dataset:")
print(rfm.head())

print("\nRFM Shape:", rfm.shape)

# -----------------------------------------
# 3. Log Transformation
# -----------------------------------------

rfm_features = rfm[["Recency", "Frequency", "Monetary"]].copy()

rfm_log = np.log1p(rfm_features)

# -----------------------------------------
# 4. Standardization
# -----------------------------------------

scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm_log)

# -----------------------------------------
# 5. Elbow Method
# -----------------------------------------

print("\nCalculating Elbow Method...")

inertia = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(rfm_scaled)

    inertia.append(model.inertia_)

plt.figure(figsize=(9, 5))

plt.plot(
    range(2, 9),
    inertia,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")

plt.tight_layout()
plt.savefig("outputs/rfm/elbow_curve.png", dpi=300)
plt.close()

# -----------------------------------------
# 6. Silhouette Score
# -----------------------------------------

print("\nCalculating Silhouette Scores...")

silhouette_scores = {}

# Sample for faster evaluation
sample_size = min(5000, len(rfm_scaled))

rng = np.random.RandomState(42)

sample_indices = rng.choice(
    len(rfm_scaled),
    size=sample_size,
    replace=False
)

rfm_sample = rfm_scaled[sample_indices]

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(rfm_sample)

    score = silhouette_score(
        rfm_sample,
        labels
    )

    silhouette_scores[k] = score

    print(f"K={k}, Silhouette Score={score:.4f}")

# -----------------------------------------
# 7. Train Final KMeans Model
# -----------------------------------------

# Four segments as required by project brief
optimal_k = 4

print("\nTraining final KMeans model...")

kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

# -----------------------------------------
# 8. Interpret Customer Clusters
# -----------------------------------------

cluster_profile = rfm.groupby("Cluster")[
    ["Recency", "Frequency", "Monetary"]
].mean()

print("\nCluster Profiles:")
print(cluster_profile.round(2))

# Composite business score:
# Lower Recency is better; higher Frequency
# and Monetary are better.

normalized_profile = cluster_profile.rank(pct=True)

cluster_score = (
    normalized_profile["Frequency"]
    + normalized_profile["Monetary"]
    + (1 - normalized_profile["Recency"].rank(pct=True))
)

ordered_clusters = cluster_score.sort_values().index.tolist()

# Assign business labels based on cluster profiles
cluster_labels = {}

lowest_cluster = ordered_clusters[0]

if cluster_profile.loc[lowest_cluster, "Recency"] > rfm["Recency"].median():
    cluster_labels[lowest_cluster] = "At-Risk"
else:
    cluster_labels[lowest_cluster] = "Occasional"

cluster_labels[ordered_clusters[1]] = "Occasional"
cluster_labels[ordered_clusters[2]] = "Regular"
cluster_labels[ordered_clusters[3]] = "High-Value"

# Correct duplicate label if lowest cluster is Occasional
if cluster_labels[lowest_cluster] == "Occasional":
    cluster_labels[ordered_clusters[1]] = "At-Risk"

rfm["Segment"] = rfm["Cluster"].map(cluster_labels)

print("\nCustomer Segment Counts:")
print(rfm["Segment"].value_counts())

print("\nFinal Segment Profiles:")
print(
    rfm.groupby("Segment")[
        ["Recency", "Frequency", "Monetary"]
    ].mean().round(2)
)

# -----------------------------------------
# 9. Visualize Customer Clusters
# -----------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Segment",
    palette="viridis",
    alpha=0.7
)

plt.title("Customer Segmentation using KMeans")
plt.tight_layout()

plt.savefig(
    "outputs/rfm/customer_clusters.png",
    dpi=300
)

plt.close()

# -----------------------------------------
# 10. Save RFM Distribution
# -----------------------------------------

for column in ["Recency", "Frequency", "Monetary"]:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        rfm[column],
        bins=40,
        kde=True
    )

    plt.title(f"{column} Distribution")

    plt.tight_layout()

    plt.savefig(
        f"outputs/rfm/{column.lower()}_distribution.png",
        dpi=300
    )

    plt.close()

# -----------------------------------------
# 11. Save Models and Data
# -----------------------------------------

joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(cluster_labels, "models/cluster_labels.pkl")

rfm.to_csv(
    "data/processed/rfm_customers.csv",
    index=False
)

cluster_profile.to_csv(
    "data/processed/cluster_profiles.csv"
)

# -----------------------------------------
# 12. Final Results
# -----------------------------------------

print("\n================================")
print("RFM CUSTOMER SEGMENTATION DONE!")
print("================================")

print("Total Customers:", len(rfm))
print("Optimal K used:", optimal_k)
print("Silhouette Scores:", silhouette_scores)
print("Models saved successfully!")
print("RFM customer data saved successfully!")
