import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# Page Configuration & Theme-Aware Styling (High Contrast)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Personality Segmentation",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* ---------- Base ---------- */
        .main { padding-top: 1.5rem; }

        /* ---------- KPI Cards ---------- */
        .kpi-card {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.35);
            border-radius: 10px;
            padding: 16px 20px;
            text-align: center;
        }
        .kpi-label {
            font-size: 0.85rem;
            color: var(--text-color);
            opacity: 0.75;
            margin-bottom: 4px;
            font-weight: 500;
        }
        .kpi-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: var(--text-color);
        }

        /* ---------- Persona Cards ---------- */
        .persona-card {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.35);
            border-left: 5px solid #3b82f6;
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 12px;
            color: var(--text-color);
        }
        .persona-card strong {
            color: var(--text-color);
        }
        .persona-card ul {
            margin: 8px 0 0 0;
            padding-left: 18px;
            color: var(--text-color);
        }
        .persona-card li {
            margin-bottom: 4px;
            color: var(--text-color);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Data Loading & Pipeline (Cached for Speed)
# ---------------------------------------------------------
DATA_PATH = os.path.join("data", "raw", "marketing_campaign.csv")

# High-contrast colors for spending-based personas
PERSONA_COLORS = {
    # 2 clusters
    "Budget / Low Spenders": "#94a3b8",
    "High / Premium Spenders": "#3b82f6",

    # 3 clusters
    "Moderate / Value Spenders": "#f59e0b",

    # 4 clusters (main recommended)
    "Budget-Conscious / Low Spenders": "#94a3b8",
    "Value / Moderate Spenders": "#f59e0b",
    "Affluent / High Spenders": "#14b8a6",
    "Premium / Overspenders": "#3b82f6",

    # 5+ clusters
    "Very Low / Budget Spenders": "#cbd5e1",
    "Low / Cautious Spenders": "#94a3b8",
    "Cautious Spenders": "#a1a1aa",
    "High Spenders": "#14b8a6",
    "Affluent Spenders": "#0ea5e9",
    "Premium / Overspenders": "#3b82f6",
}

# Marketing playbook (only shown when k = 4)
PERSONA_META = {
    "Budget-Conscious / Low Spenders": {
        "color": "#94a3b8",
        "actions": [
            "Highlight bundle and family-pack discounts via website banners.",
            "Trigger cart-abandonment emails with modest promo codes.",
            "Focus social ad spend on everyday essentials over luxury items.",
        ],
    },
    "Value / Moderate Spenders": {
        "color": "#f59e0b",
        "actions": [
            "Use gamified first-purchase or milestone offers on web and mobile.",
            "Retarget on social media with affordable best-sellers and flash deals.",
            "A/B test shorter, mobile-first creative instead of long email promos.",
        ],
    },
    "Affluent / High Spenders": {
        "color": "#14b8a6",
        "actions": [
            "Invite to a VIP loyalty tier with early access to new releases.",
            "Cross-sell curated wine and meat pairings across store and catalog channels.",
            "Run referral rewards to acquire similar high-value households.",
        ],
    },
    "Premium / Overspenders": {
        "color": "#3b82f6",
        "actions": [
            "Offer concierge-style personalized email & catalog recommendations.",
            "Launch auto-replenishment / subscription perks for premium wine & meat categories.",
            "Promote exclusive seasonal gift sets without relying on margin-cutting discounts.",
        ],
    },
}


@st.cache_data
def load_and_prepare_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")

    # Cleaning
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y")
    df = df[(df["Year_Birth"] >= 1920) & (df["Income"] < 200000)].copy()
    df["Marital_Status"] = df["Marital_Status"].replace(
        {"Alone": "Single", "Absurd": "Single", "YOLO": "Single"}
    )

    # Feature Engineering
    snapshot_date = df["Dt_Customer"].max()
    df["Customer_Tenure_Days"] = (snapshot_date - df["Dt_Customer"]).dt.days
    df["Age"] = snapshot_date.year - df["Year_Birth"]
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Total_Transactions"] = (
        df["NumDealsPurchases"]
        + df["NumWebPurchases"]
        + df["NumCatalogPurchases"]
        + df["NumStorePurchases"]
    )
    spend_cols = [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ]
    df["Total_Spending"] = df[spend_cols].sum(axis=1)
    cmp_cols = [
        "AcceptedCmp1",
        "AcceptedCmp2",
        "AcceptedCmp3",
        "AcceptedCmp4",
        "AcceptedCmp5",
        "Response",
    ]
    df["Total_Campaigns_Accepted"] = df[cmp_cols].sum(axis=1)
    df["Accepted_Any"] = (df["Total_Campaigns_Accepted"] > 0).astype(int)
    df["CVR"] = (
        df["Total_Transactions"] / df["NumWebVisitsMonth"].replace(0, np.nan)
    ).fillna(0)

    return df.reset_index(drop=True)


def auto_label_clusters(df_clustered: pd.DataFrame) -> dict:
    """
    Dynamically labels clusters based primarily on spending level.
    Works for any k (2–7).
    """
    stats = (
        df_clustered.groupby("Cluster")[["Total_Spending", "Age", "CVR", "Income"]]
        .mean()
        .reset_index()
    )

    # Rank clusters from lowest to highest spender
    stats = stats.sort_values("Total_Spending", ascending=True).reset_index(drop=True)
    n = len(stats)

    labels = {}

    if n == 2:
        labels[int(stats.iloc[0]["Cluster"])] = "Budget / Low Spenders"
        labels[int(stats.iloc[1]["Cluster"])] = "High / Premium Spenders"

    elif n == 3:
        labels[int(stats.iloc[0]["Cluster"])] = "Budget / Low Spenders"
        labels[int(stats.iloc[1]["Cluster"])] = "Moderate / Value Spenders"
        labels[int(stats.iloc[2]["Cluster"])] = "High / Premium Spenders"

    elif n == 4:
        labels[int(stats.iloc[0]["Cluster"])] = "Budget-Conscious / Low Spenders"
        labels[int(stats.iloc[1]["Cluster"])] = "Value / Moderate Spenders"
        labels[int(stats.iloc[2]["Cluster"])] = "Affluent / High Spenders"
        labels[int(stats.iloc[3]["Cluster"])] = "Premium / Overspenders"

    elif n == 5:
        labels[int(stats.iloc[0]["Cluster"])] = "Very Low / Budget Spenders"
        labels[int(stats.iloc[1]["Cluster"])] = "Low / Cautious Spenders"
        labels[int(stats.iloc[2]["Cluster"])] = "Moderate / Value Spenders"
        labels[int(stats.iloc[3]["Cluster"])] = "High Spenders"
        labels[int(stats.iloc[4]["Cluster"])] = "Premium / Overspenders"

    else:  # k = 6 or 7
        base_names = [
            "Very Low Spenders",
            "Low / Budget Spenders",
            "Cautious Spenders",
            "Moderate / Value Spenders",
            "High Spenders",
            "Affluent Spenders",
            "Premium / Overspenders",
        ]
        for i, row in stats.iterrows():
            labels[int(row["Cluster"])] = base_names[i]

    return labels


@st.cache_resource
def fit_pipeline(df: pd.DataFrame, k: int):
    num_cols = [
        "Income",
        "Recency",
        "NumWebVisitsMonth",
        "Customer_Tenure_Days",
        "Age",
        "Total_Children",
        "Total_Transactions",
        "Total_Spending",
        "Total_Campaigns_Accepted",
        "CVR",
    ]
    cat_cols = ["Education", "Marital_Status"]

    X_cat = pd.get_dummies(df[cat_cols], drop_first=False, dtype=float)
    X = pd.concat([df[num_cols], X_cat], axis=1)
    feature_columns = list(X.columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    sil = silhouette_score(X_pca, labels)

    return scaler, pca, kmeans, X_pca, labels, sil, feature_columns, num_cols


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.title("🎯 Segmentation Controls")
st.sidebar.caption("Adjust clustering parameters and explore segments live.")

k_clusters = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=7, value=4, step=1)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Model Pipeline**\n"
    "- Impute `Income` (median) & remove outliers\n"
    "- One-Hot Encode categoricals\n"
    "- Standardize with `StandardScaler`\n"
    "- Reduce to 3 components with `PCA`\n"
    "- Segment using `K-Means Clustering`"
)

# Load Data
if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found at `{DATA_PATH}`. Run `app.py` from your main project folder.")
    st.stop()

df_raw = load_and_prepare_data(DATA_PATH)
scaler, pca, kmeans, X_pca, labels, sil_score, feature_cols, num_cols = fit_pipeline(df_raw, k_clusters)

df = df_raw.copy()
df["Cluster"] = labels
df["PC1"] = X_pca[:, 0]
df["PC2"] = X_pca[:, 1]
df["PC3"] = X_pca[:, 2]

label_map = auto_label_clusters(df)
df["Persona"] = df["Cluster"].map(label_map)

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("Customer Personality Segmentation")
st.caption("Interactive K-Means Clustering Dashboard for Personalized Marketing Strategy")

# Top KPI Cards
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Customers Analyzed</div>'
        f'<div class="kpi-value">{len(df):,}</div></div>',
        unsafe_allow_html=True,
    )
with kpi2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Average 2-Year Spend</div>'
        f'<div class="kpi-value">${df["Total_Spending"].mean():,.0f}</div></div>',
        unsafe_allow_html=True,
    )
with kpi3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Campaign Acceptance Rate</div>'
        f'<div class="kpi-value">{df["Accepted_Any"].mean() * 100:.1f}%</div></div>',
        unsafe_allow_html=True,
    )
with kpi4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Silhouette Score (k={k_clusters})</div>'
        f'<div class="kpi-value">{sil_score:.4f}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("")

# ---------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview & Clusters", "🧠 Customer Personas", "🔮 Live Predictor", "📁 Data & Export"]
)

# ---------- TAB 1: Overview & Clusters ----------
with tab1:
    col_left, col_right = st.columns([3, 2])
    with col_left:
        fig_scatter = px.scatter(
            df,
            x="Income",
            y="Total_Spending",
            color="Persona",
            color_discrete_map=PERSONA_COLORS,
            hover_data=["Age", "Total_Transactions", "CVR", "NumWebVisitsMonth"],
            title="Income vs. Total Spending by Customer Segment",
            opacity=0.72,
            template="plotly_white",
        )
        fig_scatter.update_layout(legend_title_text="Segment", height=440)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_right:
        share_df = (
            df["Persona"]
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Persona", "count": "Customers"})
        )
        share_df.columns = ["Persona", "Customers"]
        share_df["Share (%)"] = (share_df["Customers"] / len(df) * 100).round(2)

        fig_donut = px.pie(
            share_df,
            names="Persona",
            values="Customers",
            hole=0.5,
            color="Persona",
            color_discrete_map=PERSONA_COLORS,
            title="Customer Share by Segment",
            template="plotly_white",
        )
        fig_donut.update_layout(height=440, legend_title_text="Segment")
        st.plotly_chart(fig_donut, use_container_width=True)

    # 3D PCA Cluster Explorer
    st.subheader("Interactive 3D PCA Cluster Space")
    fig_3d = px.scatter_3d(
        df,
        x="PC1",
        y="PC2",
        z="PC3",
        color="Persona",
        color_discrete_map=PERSONA_COLORS,
        hover_data=["Income", "Total_Spending", "CVR"],
        opacity=0.75,
        template="plotly_white",
    )
    fig_3d.update_layout(height=480, margin=dict(l=0, r=0, b=0, t=30))
    st.plotly_chart(fig_3d, use_container_width=True)

# ---------- TAB 2: Customer Personas ----------
with tab2:
    profile_cols = [
        "Income",
        "Total_Spending",
        "Total_Transactions",
        "CVR",
        "NumWebVisitsMonth",
        "Recency",
        "Age",
        "Total_Children",
    ]
    profile_df = df.groupby("Persona")[profile_cols].mean().round(2)
    profile_df["Customers"] = df.groupby("Persona").size()
    profile_df["Share (%)"] = (profile_df["Customers"] / len(df) * 100).round(2)
    profile_df["Accepted Any (%)"] = (df.groupby("Persona")["Accepted_Any"].mean() * 100).round(2)

    st.subheader("Segment Average Profile Table")
    st.dataframe(profile_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_visits = px.box(
            df,
            x="Persona",
            y="NumWebVisitsMonth",
            color="Persona",
            color_discrete_map=PERSONA_COLORS,
            title="Monthly Website Visits by Segment",
            template="plotly_white",
        )
        fig_visits.update_layout(showlegend=False, xaxis_title="", height=380)
        st.plotly_chart(fig_visits, use_container_width=True)

    with c2:
        acc_df = (df.groupby("Persona")["Accepted_Any"].mean() * 100).round(2).reset_index()
        acc_df.columns = ["Persona", "Acceptance Rate (%)"]
        fig_acc = px.bar(
            acc_df,
            x="Persona",
            y="Acceptance Rate (%)",
            color="Persona",
            color_discrete_map=PERSONA_COLORS,
            text="Acceptance Rate (%)",
            title="Campaign Acceptance Rate by Segment (%)",
            template="plotly_white",
        )
        fig_acc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_acc.update_layout(showlegend=False, xaxis_title="", height=380)
        st.plotly_chart(fig_acc, use_container_width=True)

    st.subheader("Normalized Persona Fingerprint (Radar Chart)")
    norm_cols = ["Income", "Total_Spending", "Total_Transactions", "CVR", "NumWebVisitsMonth", "Total_Campaigns_Accepted"]
    norm_stats = df.groupby("Persona")[norm_cols].mean()
    norm_scaled = (norm_stats - norm_stats.min()) / (norm_stats.max() - norm_stats.min() + 1e-9)

    fig_radar = go.Figure()
    for persona_name in norm_scaled.index:
        vals = norm_scaled.loc[persona_name].tolist()
        vals += vals[:1]
        color = PERSONA_COLORS.get(persona_name, "#64748b")
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals,
                theta=norm_cols + [norm_cols[0]],
                fill="toself",
                name=persona_name,
                line_color=color,
                fillcolor=color,
                opacity=0.45,
            )
        )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=440,
        template="plotly_white",
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Show marketing playbook only for the recommended 4-cluster solution
    if k_clusters == 4:
        st.subheader("Recommended Marketing Playbook")
        for name, meta in PERSONA_META.items():
            actions_html = "".join(f"<li>{a}</li>" for a in meta["actions"])
            st.markdown(
                f'<div class="persona-card" style="border-left-color: {meta["color"]};">'
                f"<strong>{name}</strong><ul>{actions_html}</ul></div>",
                unsafe_allow_html=True,
            )

# ---------- TAB 3: Live Predictor ----------
with tab3:
    st.subheader("Predict a Customer's Segment in Real Time")
    st.caption("Adjust the customer profile below to classify them using your live PCA + K-Means model.")

    with st.form("predict_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            in_income = st.number_input("Annual Income ($)", min_value=1000, max_value=200000, value=68000, step=1000)
            in_age = st.slider("Age (years)", min_value=18, max_value=95, value=45)
            in_children = st.selectbox("Total Children at Home", [0, 1, 2, 3], index=0)
            in_edu = st.selectbox("Education", sorted(df["Education"].unique().tolist()), index=2)
        with p2:
            in_spend = st.number_input("Total 2-Year Spending ($)", min_value=0, max_value=3000, value=1200, step=50)
            in_tx = st.slider("Total Transactions", min_value=0, max_value=50, value=21)
            in_visits = st.slider("Website Visits / Month", min_value=0, max_value=20, value=3)
            in_marital = st.selectbox("Marital Status", sorted(df["Marital_Status"].unique().tolist()), index=1)
        with p3:
            in_recency = st.slider("Recency (days since last purchase)", min_value=0, max_value=100, value=30)
            in_tenure = st.slider("Customer Tenure (days)", min_value=0, max_value=800, value=365)
            in_cmps = st.slider("Past Campaigns Accepted (0–6)", min_value=0, max_value=6, value=1)

        submitted = st.form_submit_button("Predict Customer Segment", type="primary")

    if submitted:
        in_cvr = in_tx / in_visits if in_visits > 0 else 0.0
        row_dict = {col: 0.0 for col in feature_cols}
        row_dict.update(
            {
                "Income": in_income,
                "Recency": in_recency,
                "NumWebVisitsMonth": in_visits,
                "Customer_Tenure_Days": in_tenure,
                "Age": in_age,
                "Total_Children": in_children,
                "Total_Transactions": in_tx,
                "Total_Spending": in_spend,
                "Total_Campaigns_Accepted": in_cmps,
                "CVR": in_cvr,
            }
        )
        edu_col = f"Education_{in_edu}"
        mar_col = f"Marital_Status_{in_marital}"
        if edu_col in row_dict:
            row_dict[edu_col] = 1.0
        if mar_col in row_dict:
            row_dict[mar_col] = 1.0

        input_df = pd.DataFrame([row_dict])[feature_cols]
        input_scaled = scaler.transform(input_df)
        input_pca = pca.transform(input_scaled)
        pred_cluster = int(kmeans.predict(input_pca)[0])
        pred_persona = label_map[pred_cluster]

        st.success(f"### Predicted Segment: **{pred_persona}**  *(Cluster {pred_cluster})*")
        st.write(f"**Estimated Conversion Rate (CVR):** `{in_cvr:.2f}` transactions per monthly web visit")

        if pred_persona in PERSONA_META:
            st.markdown("**Tailored Marketing Recommendations:**")
            for act in PERSONA_META[pred_persona]["actions"]:
                st.markdown(f"- {act}")

# ---------- TAB 4: Data & Export ----------
with tab4:
    st.subheader("Explore & Download Segmented Dataset")
    selected_personas = st.multiselect(
        "Filter by Segment:",
        options=sorted(df["Persona"].unique().tolist()),
        default=sorted(df["Persona"].unique().tolist()),
    )
    filtered_df = df[df["Persona"].isin(selected_personas)]
    st.write(f"Showing **{len(filtered_df):,}** of **{len(df):,}** customers.")

    display_cols = [
        "ID",
        "Persona",
        "Income",
        "Total_Spending",
        "Total_Transactions",
        "CVR",
        "Age",
        "Total_Children",
        "NumWebVisitsMonth",
        "Total_Campaigns_Accepted",
        "Recency",
    ]
    st.dataframe(filtered_df[display_cols], use_container_width=True, height=380)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Segmented Data (CSV)",
        data=csv_bytes,
        file_name="customer_segments_output.csv",
        mime="text/csv",
    )