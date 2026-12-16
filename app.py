
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from scipy.sparse import load_npz


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Shopper Spectrum | Retail Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# PREMIUM CSS THEME
# ==========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F1F5F9;
    color: #142B4A;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101D35 0%,
        #172B49 100%
    );
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

[data-testid="stSidebar"] h1 {
    color: #FFFFFF !important;
    font-weight: 800;
}

[data-testid="stSidebar"] hr {
    border-color: #34445E;
}

/* Headings */
h1 {
    color: #142B4A !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #1E3A5F !important;
    font-weight: 700 !important;
}

/* Paragraphs */
p {
    color: #475569;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(15,23,42,0.05);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #142B4A !important;
    font-weight: 800;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        135deg,
        #0D9488,
        #0F766E
    );
    color: white !important;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
    min-height: 43px;
}

.stButton > button:hover {
    background: #115E59;
    border: none;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: white;
    border-radius: 9px;
}

/* Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Tables */
[data-testid="stDataFrame"] {
    border-radius: 12px;
}

/* Footer */
footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# PLOTLY THEME
# ==========================================================

CHART_COLORS = [
    "#0D9488",
    "#2563EB",
    "#F59E0B",
    "#8B5CF6",
    "#EC4899",
    "#64748B"
]


def style_chart(fig, height=380):

    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Arial",
            color="#142B4A"
        ),
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=30
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    return fig


# ==========================================================
# LOAD MACHINE LEARNING MODELS
# ==========================================================

@st.cache_resource
def load_models():

    kmeans = joblib.load(
        "models/kmeans_model.pkl"
    )

    scaler = joblib.load(
        "models/scaler.pkl"
    )

    cluster_labels = joblib.load(
        "models/cluster_labels.pkl"
    )

    product_data = joblib.load(
        "models/product_names.pkl"
    )

    similarity_matrix = load_npz(
        "models/product_similarity.npz"
    )

    return (
        kmeans,
        scaler,
        cluster_labels,
        product_data,
        similarity_matrix
    )


# ==========================================================
# LOAD DATASETS
# ==========================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/processed/cleaned_retail.csv",
        parse_dates=["InvoiceDate"]
    )

    rfm = pd.read_csv(
        "data/processed/rfm_customers.csv"
    )

    return df, rfm


# ==========================================================
# LOAD APPLICATION RESOURCES
# ==========================================================

try:

    (
        kmeans,
        scaler,
        cluster_labels,
        product_data,
        similarity_matrix
    ) = load_models()

    df, rfm = load_data()

    APP_READY = True
    LOAD_ERROR = None

except Exception as error:

    APP_READY = False
    LOAD_ERROR = str(error)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_recommendations(product_name, top_n=5):

    product_to_index = product_data["product_to_index"]

    product_index = product_to_index.get(
        product_name.strip().upper()
    )

    if product_index is None:
        return []

    similarities = (
        similarity_matrix[product_index]
        .toarray()
        .ravel()
    )

    similarities[product_index] = 0

    top_indices = np.argsort(
        similarities
    )[::-1]

    results = []

    for index in top_indices:

        score = float(similarities[index])

        if score <= 0:
            break

        results.append({
            "Product": product_data["display_names"][index],
            "Similarity Score": round(score, 4)
        })

        if len(results) == top_n:
            break

    return results


def predict_segment(recency, frequency, monetary):

    input_data = pd.DataFrame(
        [[recency, frequency, monetary]],
        columns=[
            "Recency",
            "Frequency",
            "Monetary"
        ]
    )

    input_log = np.log1p(input_data)

    input_scaled = scaler.transform(
        input_log
    )

    cluster = int(
        kmeans.predict(input_scaled)[0]
    )

    segment = cluster_labels[cluster]

    return cluster, segment


def get_segment_description(segment):

    descriptions = {

        "High-Value":
        "Frequent and recent purchasers with high spending. "
        "Reward them with loyalty benefits and premium offers.",

        "Regular":
        "Customers with moderate purchase frequency and spending. "
        "Encourage repeat purchases through personalized promotions.",

        "Occasional":
        "Customers with relatively low purchase frequency. "
        "Use cross-selling and targeted product campaigns.",

        "At-Risk":
        "Customers who have not purchased recently. "
        "Consider retention campaigns and re-engagement offers."

    }

    return descriptions.get(
        segment,
        "Analyze customer purchase behavior for better engagement."
    )


def section_header(title, subtitle):

    st.title(title)

    st.markdown(
        f"<p style='color:#64748B;font-size:16px;'>{subtitle}</p>",
        unsafe_allow_html=True
    )


# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.markdown(
    """
    <div style="padding:10px 0 20px 0;">
        <h1 style="font-size:27px;color:white;">
            🛒 Shopper Spectrum
        </h1>
        <p style="color:#AFC0D8;font-size:13px;">
            CUSTOMER INTELLIGENCE PLATFORM
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Product Recommendations",
        "Customer Segmentation",
        "EDA Insights"
    ],
    index=0
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div style="
        background:#203653;
        padding:15px;
        border-radius:12px;
    ">
        <p style="color:#5EEAD4;font-weight:700;">
            MACHINE LEARNING PROJECT
        </p>
        <p style="font-size:13px;color:#D5DFED;">
            Domain: E-Commerce & Retail Analytics
        </p>
        <p style="font-size:13px;color:#D5DFED;">
            Algorithms:
            <br>KMeans Clustering
            <br>Collaborative Filtering
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Shopper Spectrum | Version 1.0"
)


# ==========================================================
# APPLICATION ERROR HANDLING
# ==========================================================

if not APP_READY:

    st.error(
        "Application resources could not be loaded."
    )

    st.code(LOAD_ERROR)

    st.info(
        "Check that all trained models and processed datasets "
        "are present in the project folders."
    )

    st.stop()


# ==========================================================
# PAGE 1: DASHBOARD
# ==========================================================

if page == "Dashboard":

    section_header(
        "Welcome to Shopper Spectrum",
        "A unified platform for customer intelligence "
        "and personalized retail analytics."
    )

    st.markdown("")

    # KPI calculations

    total_customers = df["Customer ID"].nunique()

    total_products = df["Description"].nunique()

    total_orders = df["Invoice"].nunique()

    total_revenue = df["TotalAmount"].sum()

    # KPI cards

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Total Customers",
            f"{total_customers:,}",
            help="Unique customers in the dataset"
        )

    with c2:
        st.metric(
            "Total Products",
            f"{total_products:,}",
            help="Unique product descriptions"
        )

    with c3:
        st.metric(
            "Total Orders",
            f"{total_orders:,}",
            help="Unique invoices"
        )

    with c4:
        st.metric(
            "Total Revenue",
            f"£{total_revenue:,.0f}",
            help="Revenue from cleaned transactions"
        )

    st.markdown("---")

    # Revenue and customer analytics

    left, right = st.columns(2)

    with left:

        st.markdown("### Revenue by Month")

        monthly_revenue = (
            df.assign(
                Month=df["InvoiceDate"].dt.to_period("M").astype(str)
            )
            .groupby("Month")["TotalAmount"]
            .sum()
            .reset_index()
        )

        fig = px.line(
            monthly_revenue,
            x="Month",
            y="TotalAmount",
            markers=True,
            color_discrete_sequence=["#0D9488"]
        )

        fig.update_traces(
            line=dict(width=3)
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Revenue (£)"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.markdown("### Customer Segment Distribution")

        segment_counts = (
            rfm["Segment"]
            .value_counts()
            .reset_index()
        )

        segment_counts.columns = [
            "Segment",
            "Customers"
        ]

        fig = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            hole=0.55,
            color_discrete_sequence=CHART_COLORS
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.markdown("### Top 10 Countries")

        country_data = (
            df.groupby("Country")["Invoice"]
            .nunique()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        country_data.columns = [
            "Country",
            "Transactions"
        ]

        fig = px.bar(
            country_data.sort_values("Transactions"),
            x="Transactions",
            y="Country",
            orientation="h",
            color="Transactions",
            color_continuous_scale="Teal"
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.markdown("### Top 10 Products")

        top_products = (
            df.groupby("Description")["Quantity"]
            .sum()
            .nlargest(10)
            .sort_values()
            .reset_index()
        )

        top_products.columns = [
            "Product",
            "Quantity"
        ]

        fig = px.bar(
            top_products,
            x="Quantity",
            y="Product",
            orientation="h",
            color="Quantity",
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("---")

    st.markdown("### Platform Capabilities")

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.markdown("#### 🎯 Customer Segmentation")

            st.write(
                "Identify customer groups using RFM analysis "
                "and KMeans clustering."
            )

            st.caption(
                "Recency | Frequency | Monetary"
            )

    with c2:

        with st.container(border=True):

            st.markdown("#### 🛍️ Product Recommendations")

            st.write(
                "Discover similar products using item-based "
                "collaborative filtering."
            )

            st.caption(
                "Purchase Matrix | Cosine Similarity"
            )


# ==========================================================
# PAGE 2: PRODUCT RECOMMENDATIONS
# ==========================================================

elif page == "Product Recommendations":

    section_header(
        "Product Recommendation Engine",
        "Discover products that are frequently purchased "
        "by similar customers."
    )

    st.markdown("")

    product_names = product_data["product_names"]

    display_names = product_data["display_names"]

    # Searchable product dropdown

    with st.container(border=True):

        st.markdown("### Find Similar Products")

        st.write(
            "Select a product to generate personalized "
            "product recommendations."
        )

        product_input = st.selectbox(
            "Search Product",
            options=display_names,
            index=None,
            placeholder="Type or select a product...",
            key="selected_product"
        )

        recommend_button = st.button(
            "✨ Get Recommendations",
            use_container_width=True
        )

    if recommend_button:

        if not product_input:

            st.warning(
                "Please select a product first."
            )

        else:

            recommendations = get_recommendations(
                product_input,
                top_n=5
            )

            st.markdown("---")

            st.markdown("### Recommendation Results")

            st.success(
                f"Products similar to: {product_input}"
            )

            if recommendations:

                cols = st.columns(5)

                for i, item in enumerate(recommendations):

                    with cols[i]:

                        with st.container(border=True):

                            st.markdown(
                                f"### #{i+1}"
                            )

                            st.markdown(
                                "**Recommended Product**"
                            )

                            st.write(
                                item["Product"]
                            )

                            st.metric(
                                "Similarity",
                                f'{item["Similarity Score"]:.4f}'
                            )

                st.markdown("---")

                recommendation_df = pd.DataFrame(
                    recommendations
                )

                st.markdown(
                    "### Recommendation Comparison"
                )

                fig = px.bar(
                    recommendation_df,
                    x="Product",
                    y="Similarity Score",
                    color="Similarity Score",
                    color_continuous_scale="Teal",
                    text="Similarity Score"
                )

                fig.update_layout(
                    xaxis_title="Recommended Product",
                    yaxis_title="Cosine Similarity"
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

                st.download_button(
                    "⬇ Download Recommendations",
                    data=recommendation_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="product_recommendations.csv",
                    mime="text/csv"
                )

            else:

                st.info(
                    "No similar products were found."
                )

    else:

        st.markdown("---")

        st.info(
            "Select a product and click Get Recommendations "
            "to view the top 5 similar products."
        )

    st.markdown("---")

    st.markdown("### Recommendation Technology")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Products",
        f'{len(product_names):,}'
    )

    c2.metric(
        "Total Customers",
        f'{len(product_data["display_names"]):,}' 
        if False else f'{df["Customer ID"].nunique():,}'
    )

    c3.metric(
        "Recommendation Method",
        "Item-Based CF"
    )


# ==========================================================
# PAGE 3: CUSTOMER SEGMENTATION
# ==========================================================

elif page == "Customer Segmentation":

    section_header(
        "Customer Segmentation",
        "Predict customer value segments using "
        "Recency, Frequency and Monetary analysis."
    )

    st.markdown("")

    st.markdown("### Enter Customer Behaviour")

    with st.container(border=True):

        c1, c2, c3 = st.columns(3)

        with c1:

            recency = st.number_input(
                "Recency (Days)",
                min_value=0,
                max_value=5000,
                value=30,
                step=1
            )

            st.caption(
                "Days since the customer's last purchase."
            )

        with c2:

            frequency = st.number_input(
                "Frequency (Purchases)",
                min_value=1,
                max_value=100000,
                value=5,
                step=1
            )

            st.caption(
                "Number of unique invoices."
            )

        with c3:

            monetary = st.number_input(
                "Monetary (£)",
                min_value=0.01,
                max_value=100000000.0,
                value=1000.0,
                step=100.0
            )

            st.caption(
                "Total amount spent by the customer."
            )

        predict_button = st.button(
            "🔍 Predict Customer Segment",
            use_container_width=True
        )

    if predict_button:

        cluster, segment = predict_segment(
            recency,
            frequency,
            monetary
        )

        st.markdown("---")

        st.markdown("### Prediction Result")

        with st.container(border=True):

            if segment == "High-Value":

                st.success(
                    "🌟 HIGH-VALUE CUSTOMER"
                )

            elif segment == "At-Risk":

                st.warning(
                    "⚠️ AT-RISK CUSTOMER"
                )

            elif segment == "Regular":

                st.info(
                    "🛍️ REGULAR CUSTOMER"
                )

            else:

                st.info(
                    "🛒 OCCASIONAL CUSTOMER"
                )

            st.markdown(
                f"## {segment}"
            )

            st.write(
                get_segment_description(segment)
            )

            st.caption(
                f"Predicted KMeans Cluster: {cluster}"
            )

        st.markdown("### Customer Input Summary")

        a, b, c = st.columns(3)

        a.metric(
            "Recency",
            f"{recency} Days"
        )

        b.metric(
            "Frequency",
            f"{frequency}"
        )

        c.metric(
            "Monetary",
            f"£{monetary:,.2f}"
        )

    st.markdown("---")

    st.markdown("### Existing Customer Segment Analysis")

    segment_profile = (
        rfm.groupby("Segment")
        .agg(
            Customers=("Customer ID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean")
        )
        .reset_index()
    )

    segment_profile[
        [
            "Avg_Recency",
            "Avg_Frequency",
            "Avg_Monetary"
        ]
    ] = segment_profile[
        [
            "Avg_Recency",
            "Avg_Frequency",
            "Avg_Monetary"
        ]
    ].round(2)

    st.dataframe(
        segment_profile,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Customer Distribution")

    fig = px.bar(
        segment_profile,
        x="Segment",
        y="Customers",
        color="Segment",
        text="Customers",
        color_discrete_sequence=CHART_COLORS
    )

    fig.update_layout(
        xaxis_title="Customer Segment",
        yaxis_title="Number of Customers",
        showlegend=False
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.markdown("### RFM Cluster Visualization")

    fig = px.scatter(
        rfm,
        x="Recency",
        y="Monetary",
        color="Segment",
        hover_data=[
            "Frequency",
            "Customer ID"
        ],
        color_discrete_sequence=CHART_COLORS,
        opacity=0.65
    )

    fig.update_layout(
        xaxis_title="Recency (Days)",
        yaxis_title="Monetary (£)"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )


# ==========================================================
# PAGE 4: EDA INSIGHTS
# ==========================================================

elif page == "EDA Insights":

    section_header(
        "Exploratory Data Analysis",
        "Explore purchasing patterns, revenue trends "
        "and product demand across the retail dataset."
    )

    st.markdown("")

    # ------------------------------------------
    # Revenue by Country
    # ------------------------------------------

    st.markdown("### Revenue by Country")

    country_revenue = (
        df.groupby("Country")["TotalAmount"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig = px.bar(
        country_revenue.sort_values("TotalAmount"),
        x="TotalAmount",
        y="Country",
        orientation="h",
        color="TotalAmount",
        color_continuous_scale="Teal"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    # ------------------------------------------
    # Product Quantity
    # ------------------------------------------

    st.markdown("### Top Selling Products")

    top_products = (
        df.groupby("Description")["Quantity"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig = px.bar(
        top_products.sort_values("Quantity"),
        x="Quantity",
        y="Description",
        orientation="h",
        color="Quantity",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    # ------------------------------------------
    # Monthly Revenue
    # ------------------------------------------

    st.markdown("### Monthly Revenue Trend")

    monthly = (
        df.assign(
            Month=df["InvoiceDate"].dt.to_period("M").astype(str)
        )
        .groupby("Month")["TotalAmount"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="Month",
        y="TotalAmount",
        markers=True,
        color_discrete_sequence=["#0D9488"]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    # ------------------------------------------
    # Customer Spending Distribution
    # ------------------------------------------

    st.markdown("### Customer Spending Distribution")

    customer_spending = (
        df.groupby("Customer ID")["TotalAmount"]
        .sum()
        .reset_index()
    )

    fig = px.histogram(
        customer_spending,
        x="TotalAmount",
        nbins=50,
        color_discrete_sequence=["#2563EB"]
    )

    fig.update_layout(
        xaxis_title="Customer Spending (£)",
        yaxis_title="Number of Customers"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    # ------------------------------------------
    # RFM Distributions
    # ------------------------------------------

    st.markdown("### RFM Feature Distributions")

    rfm_feature = st.selectbox(
        "Select RFM Feature",
        [
            "Recency",
            "Frequency",
            "Monetary"
        ]
    )

    fig = px.histogram(
        rfm,
        x=rfm_feature,
        nbins=40,
        color_discrete_sequence=["#0D9488"]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    # ------------------------------------------
    # Download Data
    # ------------------------------------------

    st.markdown("---")

    st.markdown("### Download Analytical Data")

    st.download_button(
        "⬇ Download Cleaned Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_retail.csv",
        mime="text/csv"
    )

    st.download_button(
        "⬇ Download Customer Segments",
        data=rfm.to_csv(index=False).encode("utf-8"),
        file_name="customer_segments.csv",
        mime="text/csv"
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        padding:15px;
        color:#64748B;
        font-size:13px;
    ">
        <b style="color:#0D9488;">SHOPPER SPECTRUM</b>
        <br>
        Customer Segmentation & Product Recommendations
        <br>
        Powered by Python | Pandas | Scikit-learn | Streamlit
        <br><br>
        E-Commerce & Retail Analytics
    </div>
    """,
    unsafe_allow_html=True
)
