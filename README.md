<<<<<<< HEAD
# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

## 📌 Project Overview

Shopper Spectrum is a Machine Learning-based E-Commerce Analytics application that analyzes customer purchasing behavior, identifies meaningful customer segments using RFM analysis and K-Means clustering, and recommends similar products using Item-Based Collaborative Filtering.

The project helps online retailers understand customer behavior, improve customer retention, and provide personalized product recommendations.

## 🎯 Problem Statement

E-commerce businesses generate large volumes of transactional data. Analyzing this data helps identify customer purchasing patterns, segment customers based on their value, and recommend relevant products.

This project uses historical online retail transactions to develop a customer segmentation model and a product recommendation system.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Streamlit
- Plotly
- Pickle

## 📂 Dataset

**Dataset:** UCI Online Retail II

The dataset contains online retail transactions from 2009 to 2011.

Important columns:
- Invoice
- StockCode
- Description
- Quantity
- InvoiceDate
- Price
- Customer ID
- Country

## ⚙️ Project Workflow

### 1. Data Preprocessing
- Removed records with missing Customer IDs.
- Excluded cancelled invoices.
- Removed invalid quantities and prices.
- Handled missing product descriptions.
- Created TotalAmount feature.

### 2. Exploratory Data Analysis
- Country-wise transaction analysis.
- Top-selling product analysis.
- Monthly revenue trends.
- Customer spending analysis.
- Revenue and transaction distributions.

### 3. Customer Segmentation – RFM Analysis

Calculated three customer features:

- **Recency:** Days since the customer's last purchase.
- **Frequency:** Number of transactions made by the customer.
- **Monetary:** Total amount spent by the customer.

Applied StandardScaler and K-Means clustering to identify four customer segments:

| Segment | Description |
|---|---|
| High-Value | High spending and frequent purchases |
| Regular | Consistent purchasing customers |
| Occasional | Customers with limited purchases |
| At-Risk | Customers inactive for a long period |

### 4. Product Recommendation System

Implemented Item-Based Collaborative Filtering.

- Created Customer–Product interaction matrix.
- Calculated cosine similarity between products.
- Generated Top 5 similar product recommendations.
- Saved the similarity matrix for application use.

## 📊 Model Results

- Cleaned transactions: 779,425
- Unique customers: 5,878
- Products in recommendation matrix: 5,240
- Customer segments: 4
- Recommendation method: Item-Based Collaborative Filtering
- Similarity metric: Cosine Similarity

### K-Means Silhouette Evaluation

| Clusters (K) | Silhouette Score |
|---|---:|
| 2 | 0.4403 |
| 3 | 0.3478 |
| 4 | 0.3649 |
| 5 | 0.3444 |

Four clusters were selected to support the four required business-oriented customer segments.

## 📱 Streamlit Application Features

### Product Recommendation
- Select a product.
- Generate five similar product recommendations.
- View similarity scores.

### Customer Segmentation
- Enter Recency.
- Enter Frequency.
- Enter Monetary value.
- Predict the customer segment.

### Analytics Dashboard
- Revenue trends.
- Customer segment distribution.
- Product and country analytics.
- Interactive visualizations.

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/harshithkotra/Shopper-Spectrum.git
cd Shopper-Spectrum
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 📁 Project Structure

```text
Shopper-Spectrum/
│
├── app.py
├── preprocessing.py
├── eda.py
├── rfm_model.py
├── recommendation_model.py
├── generate_heatmap.py
├── check_data.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   ├── cluster_labels.pkl
│   ├── product_names.pkl
│   ├── product_similarity.npz
│   └── popular_products.pkl
│
├── outputs/
│   ├── eda/
│   ├── rfm/
│   └── recommendations/
│
├── requirements.txt
└── README.md
```

## 💼 Business Use Cases

- Targeted customer marketing campaigns.
- Personalized product recommendations.
- Customer retention and churn prevention.
- Customer purchasing behavior analysis.
- Inventory planning and optimization.

## 👨‍💻 Author

**Harshith Kotra**

GitHub: https://github.com/harshithkotra

## 📌 Conclusion
code README.md
Shopper Spectrum demonstrates how Machine Learning and data analytics can transform retail transaction data into actionable business insights through customer segmentation and personalized product recommendations.
=======
# Shopper-Spectrum
Customer Segmentation and Product Recommendations in E-Commerce using Machine Learning
>>>>>>> 06b18d8b429e5b061d3eb9906c1054e73db0cda5
