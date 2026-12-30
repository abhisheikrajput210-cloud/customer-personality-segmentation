# 🎯 Customer Personality Segmentation

An end-to-end **unsupervised machine learning** project and interactive **Streamlit** web application that segments marketing campaign customers into actionable personas using **PCA** and **K-Means Clustering**.

[![Live Demo](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](<https://customer--personality--segmentation.streamlit.app/>)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means%20%7C%20PCA-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

> **🚀 Live Interactive Dashboard:** [Launch Streamlit App](<YOUR-STREAMLIT-APP-URL>)  
> **📊 Full Analysis Report:** `outputs/reports/customer_personality_segementation.html`

---

## 📌 Project Overview

Treating every customer the same wastes marketing spend and lowers conversion rates. This project analyzes the **Marketing Campaign** dataset (`2,240 rows × 29 features`, tab-separated) to uncover natural customer segments and translate them into data-backed marketing strategies.

### Key Highlights
- **Data Preparation & Feature Engineering:** Handled missing `Income` values (median imputation), fixed `Dt_Customer` datetime parsing, removed unrealistic outliers (`Year_Birth < 1920`, `Income = $666,666`), standardized `Marital_Status`, and engineered **7+ behavioral features** including `Customer_Tenure_Days`, `Age`, `Total_Children`, `Total_Transactions`, `Total_Spending`, `Total_Campaigns_Accepted`, and `CVR` (Conversion Rate).
- **Exploratory Data Analysis (EDA):** Generated **13 visualizations** covering demographics, product categories, purchase channels, campaign acceptance, CVR relationships, Income vs. Total Spending (`Pearson r = 0.79`, `Spearman ρ = 0.85`), and a correlation heatmap.
- **Clustering Pipeline:** One-Hot Encoded categorical features, scaled with `StandardScaler`, reduced dimensionality with **PCA (3 components)**, evaluated `k = 2..8` using the **Elbow/Distortion method** and **Silhouette Score**, and selected **`k = 4`** (`Silhouette Score = 0.3299`).
- **Interactive Dashboard (`app.py`):** Muted dark-mode intelligence UI featuring a 2×2 persona playbook grid, normalized radar fingerprint, 3D PCA cluster explorer, live customer segment predictor, and CSV export.

---

## 🧠 Customer Personas Identified (`k = 4`)

| Cluster | Persona Label | Share (%) | Avg Income | Avg Spend | Avg Transactions | Avg CVR | Avg Web Visits/Mo | Accepted Any Campaign |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Budget-Conscious Families** | 34.12% | $37,167 | $173 | 9.86 | 1.59 | 6.59 | 17.17% |
| **1** | **Affluent Loyalists** | 19.77% | $70,425 | $1,152 | 21.37 | 7.43 | 3.87 | 42.76% |
| **2** | **VIP High-Converting Elites** | 21.91% | $72,357 | $1,222 | 21.27 | 8.84 | 3.40 | 42.86% |
| **3** | **Younger Value Browsers** | 24.19% | $39,233 | $213 | 10.85 | 1.84 | 6.45 | 14.42% |

**Next-Quarter Priority Segment:** **Cluster 2 — VIP High-Converting Elites** (highest spending at **$1,222**, highest conversion efficiency at **8.84**, and highest campaign acceptance at **42.86%**).

---

## 📂 Project Structure

```text
customer-personality-segmentation/
├── data/
│   ├── raw/
│   │   └── marketing_campaign.csv
│   └── processed/
│       └── marketing_campaign_cleaned.csv
├── notebooks/
│   └── customer_personality_segementation.ipynb
├── outputs/
│   ├── figures/
│   └── reports/
│       └── customer_personality_segementation.html
├── app.py
├── requirements.txt
└── README.md
