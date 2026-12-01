import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Online Retail Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

DATA_PATH = Path(__file__).parent / "Online Retail.xlsx"
FEATURES = ["Recency", "Frequency", "Monetary", "AverageTransactionValue"]


@st.cache_data(show_spinner=False)
def load_transactions(file_bytes=None):
    """Load the included Excel file or an uploaded copy."""
    if file_bytes:
        return pd.read_excel(io.BytesIO(file_bytes))
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Online Retail.xlsx was not found. Place it beside app.py or upload it in the sidebar."
        )
    return pd.read_excel(DATA_PATH)


@st.cache_data(show_spinner="Preparing customer data and clustering models...")
def prepare_customer_segments(file_bytes, number_of_clusters, eps, min_samples):
    """Apply the same preparation and clustering workflow as the notebook."""
    raw = load_transactions(file_bytes)

    df = raw.dropna(subset=["CustomerID"]).copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    customers = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda dates: (snapshot_date - dates.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalAmount", "sum"),
        TotalTransactions=("InvoiceNo", "nunique")
    )

    customers["AverageTransactionValue"] = (
        customers["Monetary"] / customers["TotalTransactions"]
    )
    customers = customers.replace([np.inf, -np.inf], np.nan).dropna()

    model_data = customers[FEATURES].copy()
    for col in ["Monetary", "Frequency", "AverageTransactionValue"]:
        model_data[col] = np.log1p(model_data[col])

    scaler = StandardScaler()
    scaled = scaler.fit_transform(model_data)

    kmeans = KMeans(
        n_clusters=number_of_clusters,
        random_state=42,
        n_init=10
    )
    customers["KMeans_Cluster"] = kmeans.fit_predict(scaled)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    customers["DBSCAN_Cluster"] = dbscan.fit_predict(scaled)

    kmeans_score = None
    if customers["KMeans_Cluster"].nunique() >= 2:
        kmeans_score = float(
            silhouette_score(scaled, customers["KMeans_Cluster"])
        )

    dbscan_labels = customers["DBSCAN_Cluster"]
    non_noise = dbscan_labels != -1
    dbscan_cluster_count = dbscan_labels[non_noise].nunique()
    dbscan_score = None
    if dbscan_cluster_count >= 2 and non_noise.sum() > dbscan_cluster_count:
        dbscan_score = float(
            silhouette_score(scaled[non_noise], dbscan_labels[non_noise])
        )

    customers = customers.reset_index()
    cluster_profile = (
        customers.groupby("KMeans_Cluster")[FEATURES]
        .mean()
        .round(2)
        .reset_index()
    )

    return {
        "raw_rows": len(raw),
        "clean_rows": len(df),
        "customers": customers,
        "kmeans_score": kmeans_score,
        "dbscan_score": dbscan_score,
        "cluster_profile": cluster_profile,
        "dbscan_cluster_count": int(dbscan_cluster_count),
        "dbscan_noise_count": int((dbscan_labels == -1).sum())
    }


st.title("🛍️ Online Retail Customer Behaviour Analysis")
st.caption("Customer segmentation using RFM features, K-Means and DBSCAN")

with st.sidebar:
    st.header("Dashboard settings")
    uploaded = st.file_uploader(
        "Upload Online Retail.xlsx (optional)",
        type=["xlsx"],
        help="The project ZIP already includes the dataset. Upload only if you want to use another copy."
    )
    st.divider()
    st.subheader("K-Means settings")
    k_value = st.slider("Number of clusters (K)", min_value=2, max_value=8, value=4)
    st.subheader("DBSCAN settings")
    eps_value = st.slider("Epsilon (eps)", min_value=0.3, max_value=3.0, value=1.5, step=0.1)
    min_samples_value = st.slider(
        "Minimum samples", min_value=3, max_value=20, value=5
    )
    st.caption("Changing these settings reruns the clustering models.")

try:
    file_bytes = uploaded.getvalue() if uploaded is not None else None
    results = prepare_customer_segments(
        file_bytes, k_value, eps_value, min_samples_value
    )
except Exception as exc:
    st.error(f"Could not prepare the dataset: {exc}")
    st.info("Make sure the Excel file is named 'Online Retail.xlsx' and is in the same folder as app.py, or upload it using the sidebar.")
    st.stop()

customers = results["customers"]

st.success("Dataset loaded and customer segmentation completed.")

# Top-level KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total customers", f"{len(customers):,}")
k2.metric("Valid transaction rows", f"{results['clean_rows']:,}")
k3.metric("K-Means clusters", f"{customers['KMeans_Cluster'].nunique():,}")
k4.metric("Total customer spending", f"£{customers['Monetary'].sum():,.2f}")

st.divider()

tab_overview, tab_kmeans, tab_dbscan, tab_customers = st.tabs(
    ["Overview", "K-Means analysis", "DBSCAN analysis", "Customer explorer"]
)

with tab_overview:
    st.subheader("Project overview")
    st.write(
        "The dashboard cleans the transaction data, creates one row per customer, "
        "calculates Recency, Frequency, Monetary value and Average Transaction Value, "
        "then applies K-Means and DBSCAN."
    )
    a, b, c = st.columns(3)
    a.metric("Original rows", f"{results['raw_rows']:,}")
    b.metric("Rows after cleaning", f"{results['clean_rows']:,}")
    c.metric("Customers analysed", f"{len(customers):,}")

    st.subheader("Customer feature distributions")
    feature_choice = st.selectbox("Choose a customer feature", FEATURES)
    hist = px.histogram(
        customers, x=feature_choice, nbins=35,
        title=f"Distribution of {feature_choice}",
        template="plotly_white"
    )
    st.plotly_chart(hist, width="stretch")

    st.subheader("K-Means cluster sizes")
    sizes = (
        customers["KMeans_Cluster"].value_counts()
        .sort_index().rename_axis("Cluster").reset_index(name="Customers")
    )
    bar = px.bar(
        sizes, x="Cluster", y="Customers", text="Customers",
        title="Number of customers in each K-Means cluster",
        template="plotly_white"
    )
    st.plotly_chart(bar, width="stretch")

with tab_kmeans:
    st.subheader("K-Means customer segmentation")
    if results["kmeans_score"] is not None:
        st.metric("Silhouette score", f"{results['kmeans_score']:.3f}")
    else:
        st.warning("Silhouette score is unavailable because fewer than two clusters were produced.")

    st.markdown("**Average customer behaviour by cluster**")
    st.dataframe(results["cluster_profile"], width="stretch", hide_index=True)

    fig = px.scatter(
        customers, x="Recency", y="Monetary",
        color=customers["KMeans_Cluster"].astype(str),
        hover_data=["CustomerID", "Frequency", "AverageTransactionValue"],
        labels={"color": "K-Means cluster"},
        title="Customer segments: Recency vs Monetary",
        template="plotly_white"
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Cluster numbers are labels, not rankings. Interpret them using the cluster averages.")

with tab_dbscan:
    st.subheader("DBSCAN density-based clustering")
    d1, d2 = st.columns(2)
    d1.metric("DBSCAN clusters (excluding noise)", results["dbscan_cluster_count"])
    d2.metric("Noise / outlier customers", f"{results['dbscan_noise_count']:,}")

    if results["dbscan_score"] is not None:
        st.metric("Silhouette score (excluding noise)", f"{results['dbscan_score']:.3f}")
    else:
        st.warning(
            "A DBSCAN silhouette score cannot be calculated for this result. "
            "Silhouette score needs at least two clusters. Try adjusting eps and minimum samples."
        )

    db_sizes = (
        customers["DBSCAN_Cluster"].value_counts()
        .sort_index().rename_axis("DBSCAN label").reset_index(name="Customers")
    )
    db_sizes["DBSCAN label"] = db_sizes["DBSCAN label"].astype(str)
    db_bar = px.bar(
        db_sizes, x="DBSCAN label", y="Customers", text="Customers",
        title="DBSCAN cluster sizes (-1 represents noise)",
        template="plotly_white"
    )
    st.plotly_chart(db_bar, width="stretch")

    db_scatter = px.scatter(
        customers, x="Recency", y="Monetary",
        color=customers["DBSCAN_Cluster"].astype(str),
        hover_data=["CustomerID", "Frequency", "AverageTransactionValue"],
        labels={"color": "DBSCAN label"},
        title="DBSCAN customer groups",
        template="plotly_white"
    )
    st.plotly_chart(db_scatter, width="stretch")

with tab_customers:
    st.subheader("Explore individual customers")
    filter_col, search_col = st.columns([1, 2])
    model_choice = filter_col.selectbox(
        "Filter by clustering algorithm", ["K-Means", "DBSCAN"]
    )
    selected_column = "KMeans_Cluster" if model_choice == "K-Means" else "DBSCAN_Cluster"
    available_labels = sorted(customers[selected_column].unique().tolist())
    selected_labels = st.multiselect(
        "Select cluster labels",
        options=available_labels,
        default=available_labels
    )
    search_id = search_col.text_input("Search CustomerID (optional)")

    view = customers[customers[selected_column].isin(selected_labels)].copy()
    if search_id.strip():
        if search_id.strip().isdigit():
            view = view[view["CustomerID"].astype(str).str.contains(search_id.strip())]
        else:
            st.warning("CustomerID search accepts numbers only.")

    display_columns = [
        "CustomerID", "Recency", "Frequency", "Monetary",
        "TotalTransactions", "AverageTransactionValue",
        "KMeans_Cluster", "DBSCAN_Cluster"
    ]
    st.write(f"Showing **{len(view):,}** customers")
    st.dataframe(
        view[display_columns].round(2),
        width="stretch",
        hide_index=True
    )

    csv = view[display_columns].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered customer segments (CSV)",
        data=csv,
        file_name="customer_segments.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Project: Online Retail Customer Behaviour Analysis Using Clustering | "
    "Algorithms: K-Means and DBSCAN"
)
