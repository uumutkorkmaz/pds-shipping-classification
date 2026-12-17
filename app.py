# -*- coding: utf-8 -*-
"""
YBSB3003 - Programming for Data Science Term Project
E-Commerce Shipment Delay Classification App
@author: Umut Korkmaz
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# ------------------------------
# Page configuration
# ------------------------------
st.set_page_config(
    page_title="E-Commerce Shipping Delay App",
    layout="wide"
)

target_col = "Reached.on.Time_Y.N"

num_cols = [
    "Customer_care_calls",
    "Customer_rating",
    "Cost_of_the_Product",
    "Prior_purchases",
    "Discount_offered",
    "Weight_in_gms"
]

cat_cols = [
    "Warehouse_block",
    "Mode_of_Shipment",
    "Product_importance",
    "Gender"
]

predictor_cols = cat_cols + num_cols


# ------------------------------
# Load data & train model
# ------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/ecommerce_shipping.csv")


@st.cache_resource
def train_model(df):
    X = df[predictor_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Adapted from scikit-learn ColumnTransformer & Pipeline documentation
    # Fits OneHotEncoder on X_train only to prevent data leakage
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols)
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    err = 1 - acc
    cm = confusion_matrix(y_test, y_pred)

    return model, X_train, X_test, y_train, y_test, acc, err, cm


@st.cache_data
def get_feature_rankings(df):
    X = df[predictor_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 1. Random Forest feature importances (on training set only)
    pre_rf = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols)
    ])
    X_train_rf = pre_rf.fit_transform(X_train)
    X_test_rf = pre_rf.transform(X_test)

    cat_names = list(pre_rf.named_transformers_["cat"].get_feature_names_out(cat_cols))
    feature_names = num_cols + cat_names

    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf.fit(X_train_rf, y_train)

    rf_imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf.feature_importances_
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    # 2. Chi-Squared test (requires non-negative values, scaled to [0,1] on training set)
    pre_chi = ColumnTransformer([
        ("num", MinMaxScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols)
    ])
    X_train_chi = pre_chi.fit_transform(X_train)
    chi_scores, p_values = chi2(X_train_chi, y_train)

    chi2_df = pd.DataFrame({
        "Feature": feature_names,
        "Chi2_Score": chi_scores,
        "p_value": p_values
    }).sort_values(by="Chi2_Score", ascending=False).reset_index(drop=True)

    # 3. Compare all features vs top 5 features
    top5_features = list(rf_imp_df.head(5)["Feature"].values)
    top5_indices = [feature_names.index(f) for f in top5_features]

    rf_top5 = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf_top5.fit(X_train_rf[:, top5_indices], y_train)

    full_acc = accuracy_score(y_test, rf.predict(X_test_rf))
    top5_acc = accuracy_score(y_test, rf_top5.predict(X_test_rf[:, top5_indices]))

    return rf_imp_df, chi2_df, top5_features, full_acc, top5_acc


df = load_data()
df_vis = df.copy()
df_vis["Delivery_Status"] = np.where(df_vis[target_col] == 1, "1 - Delayed", "0 - On Time")

model, X_train, X_test, y_train, y_test, test_acc, test_err, cm = train_model(df)


# ------------------------------
# Sidebar
# ------------------------------
st.sidebar.title("Project Info")
st.sidebar.write("**Course:** YBSB3003 - Programming for Data Science")
st.sidebar.write("**Dataset:** E-Commerce Shipping Data")
st.sidebar.write(f"**Total Rows:** {df.shape[0]}")
st.sidebar.write("**Target:** `Reached.on.Time_Y.N`")
st.sidebar.markdown("---")
st.sidebar.subheader("Model Performance (Test Set)")
st.sidebar.write("**Model:** Random Forest")
st.sidebar.write(f"**Accuracy:** `{test_acc * 100:.2f}%`")
st.sidebar.write(f"**Error Rate (1 - Acc):** `{test_err * 100:.2f}%`")


# ------------------------------
# Main Title & Tabs
# ------------------------------
st.title("E-Commerce Shipment Delay Classification App")
st.write(
    "This Streamlit app walks through a complete data science workflow on an e-commerce shipping dataset: "
    "exploring the data, preparing it, checking which features matter most, training a Random Forest classifier, "
    "and making delivery predictions for new orders."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Tab 1 - Data Overview",
    "Tab 2 - Data Visualization",
    "Tab 3 - Data Pre-processing",
    "Tab 4 - Feature Importance & Selection",
    "Tab 5 - Classification Model",
    "Tab 6 - Make a Prediction"
])


# ------------------------------
# TAB 1 - Data Overview
# ------------------------------
with tab1:
    st.header("1. Dataset Overview & Problem Definition")

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Why This Problem Matters Today")
        st.write(
            """
            Online shopping volume grows every year, and **on-time delivery** is one of the main factors affecting
            customer satisfaction in e-commerce. When orders arrive late, customer care calls increase, ratings drop,
            and logistics teams face extra operational pressure.

            Predicting whether an order is likely to be delayed before dispatch can help e-commerce companies,
            warehouse managers, and carrier planners detect risky orders early (especially during high-discount
            campaign periods) and plan capacity more realistically.
            """
        )
        st.info(
            "**Why I Chose This Topic (LogiMatch Project):** While working on my own digital freight brokerage project "
            "called **LogiMatch** (which matches shippers with road carriers), I wanted to explore real logistics data "
            "to see how shipment weight, transport mode, warehouse blocks, and discount campaigns affect delivery delays."
        )

    with col2:
        st.subheader("Dataset Information")
        st.write("**Dataset Name:** Customer Analytics / E-Commerce Shipping Data")
        st.write("**Owner / Source:** Prachi Gopalani (Kaggle)")
        st.write("**Source Link:** [Kaggle - E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics)")
        st.write(f"**Rows:** {df.shape[0]}  |  **Columns:** {df.shape[1]}")
        st.write(
            "**What Each Row Represents:** Each row represents **one customer order / shipment** "
            "from an international e-commerce company."
        )

    st.markdown("---")
    st.subheader("Target and Predictive Variables")

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.markdown(
            """
            **Target Variable (Output):**
            - `Reached.on.Time_Y.N`: Binary categorical target showing whether the shipment arrived on time.
              According to the Kaggle dataset description:
              - `1` = **Not Reached on Time (Delayed)**
              - `0` = **Reached on Time**

            **Excluded Column:**
            - `ID`: Sequential customer ID (`1` to `10999`). It is excluded from predictors because an ID has no predictive meaning.
            """
        )
    with col_v2:
        st.markdown(
            """
            **Predictive Variables (10 Features):**
            - **Categorical (4):**
              - `Warehouse_block`: Warehouse section (`A`, `B`, `C`, `D`, `F`)
              - `Mode_of_Shipment`: Transport mode (`Flight`, `Ship`, `Road`)
              - `Product_importance`: Importance level (`low`, `medium`, `high`)
              - `Gender`: Customer gender (`F`, `M`)
            - **Numeric (6):**
              - `Customer_care_calls`: Number of inquiry calls (`2` to `7`)
              - `Customer_rating`: Rating given by customer (`1` to `5`)
              - `Cost_of_the_Product`: Product cost in USD (`96` to `310`)
              - `Prior_purchases`: Number of previous purchases (`2` to `10`)
              - `Discount_offered`: Discount percentage (`1` to `65`)
              - `Weight_in_gms`: Package weight in grams (`1001` to `7846`)
            """
        )

    st.markdown("---")
    st.subheader("Raw Data Preview")
    rows_to_show = st.slider("Select number of rows to display:", min_value=5, max_value=50, value=10)
    st.dataframe(df.head(rows_to_show))

    col_dt, col_sum = st.columns([1, 3])
    with col_dt:
        st.subheader("Data Types")
        dtypes_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values
        })
        st.dataframe(dtypes_df, hide_index=True)

    with col_sum:
        st.subheader("Summary Statistics (`describe(include='all')`)")
        desc_df = df.describe(include="all").round(2).fillna("-").astype(str)
        st.dataframe(desc_df)

    st.markdown("---")
    st.subheader("Target Variable Class Distribution")

    target_counts = df[target_col].value_counts().sort_index()
    target_pct = (target_counts / len(df) * 100).round(2)

    dist_df = pd.DataFrame({
        "Class": ["0 - Reached on Time", "1 - Delayed (Not Reached on Time)"],
        "Count": target_counts.values,
        "Percentage (%)": target_pct.values
    })

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.table(dist_df)
        st.write(
            "About **59.67%** of shipments in the dataset were delayed (`1`) and **40.33%** arrived on time (`0`). "
            "Since both classes have enough observations, we use `stratify=y` during train/test split to keep this ratio balanced."
        )
    with col_t2:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar(["0 - On Time", "1 - Delayed"], target_counts.values, color=["steelblue", "salmon"], width=0.55)
        for i in range(len(target_counts)):
            ax.text(i, target_counts.values[i] + 120, f"{target_counts.values[i]} ({target_pct.values[i]}%)", ha="center")
        ax.set_ylim(0, 7600)
        ax.set_ylabel("Count")
        ax.set_title("Class Distribution of Reached.on.Time_Y.N")
        st.pyplot(fig)


# ------------------------------
# TAB 2 - Data Visualization
# ------------------------------
with tab2:
    st.header("2. Data Visualization")
    st.write("Here we explore the numeric predictors using a **Box Plot**, a **Histogram**, and a **Scatter Plot**.")

    # 2.1 Box Plot
    st.markdown("---")
    st.subheader("2.1 Box Plot Across Target Classes")

    box_col = st.selectbox("Choose a numeric variable for Box Plot:", num_cols, index=4)

    col_b1, col_b2 = st.columns([3, 2])
    with col_b1:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        sns.boxplot(x="Delivery_Status", y=box_col, hue="Delivery_Status", data=df_vis, palette="Set2", legend=False, ax=ax)
        ax.set_title(f"Box Plot of {box_col} by Delivery Status")
        ax.set_xlabel("Delivery Status")
        ax.set_ylabel(box_col)
        st.pyplot(fig)

    with col_b2:
        st.markdown("**Explanation:**")
        if box_col == "Discount_offered":
            st.write(
                "This box plot compares `Discount_offered` between on-time (`0`) and delayed (`1`) orders. "
                "On-time orders are all between 1% and 10% discount (median = 6%), while delayed orders have a much wider "
                "box (IQR from 5% to 27%, median = 11%) and upper values going up to 65%. Because the median of the delayed "
                "group is completely outside the on-time box, discount rate is a very strong predictor for delays."
            )
        elif box_col == "Weight_in_gms":
            st.write(
                "This box plot compares package weight across the two delivery outcomes. On-time shipments (`0`) have a higher "
                "median weight (~4,663g) and cluster between 4,000g and 5,500g, whereas delayed shipments (`1`) have a much lower "
                "median (~3,279g) and spread down to 1,001g. This difference shows that lighter packages tend to get delayed more often."
            )
        else:
            m0 = df[df[target_col] == 0][box_col].median()
            m1 = df[df[target_col] == 1][box_col].median()
            st.write(
                f"This box plot compares `{box_col}` across on-time (`0`) and delayed (`1`) shipments. "
                f"The median is `{m0:.1f}` for on-time orders and `{m1:.1f}` for delayed orders, and the two boxes overlap heavily. "
                f"High overlap means `{box_col}` alone does not separate the two classes strongly, unlike discount or weight."
            )

    # 2.2 Histogram
    st.markdown("---")
    st.subheader("2.2 Histogram of Numeric Variables")

    col_hc1, col_hc2 = st.columns(2)
    with col_hc1:
        hist_col = st.selectbox("Choose a numeric variable for Histogram:", num_cols, index=5)
    with col_hc2:
        bins_val = st.slider("Number of bins:", min_value=10, max_value=40, value=20)

    col_h1, col_h2 = st.columns([3, 2])
    with col_h1:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        sns.histplot(data=df, x=hist_col, bins=bins_val, kde=True, color="teal", ax=ax)
        ax.set_title(f"Histogram of {hist_col} (bins={bins_val})")
        ax.set_xlabel(hist_col)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    with col_h2:
        st.markdown("**Explanation:**")
        sk = df[hist_col].skew()
        if hist_col == "Weight_in_gms":
            st.write(
                f"The histogram of `Weight_in_gms` (skewness = `{sk:.2f}`) shows a clear **bimodal distribution** instead of "
                "a normal bell curve. Most packages fall either into a light group (1,000g-2,000g) or a heavy group (4,000g-6,000g), "
                "with fewer medium-weight packages between 2,000g and 4,000g. For classification, this suggests threshold rules "
                "around weight ranges will be informative."
            )
        elif hist_col == "Discount_offered":
            st.write(
                f"The histogram of `Discount_offered` is strongly **right-skewed** (skewness = `{sk:.2f}`). "
                "The majority of orders have small discounts between 1% and 10%, while a long right tail reaches 65% during campaigns. "
                "As seen in the box plot, orders in this high-discount right tail belong to the delayed class."
            )
        else:
            st.write(
                f"This histogram with KDE curve shows how `{hist_col}` is distributed across all 10,999 rows (skewness = `{sk:.2f}`). "
                f"Inspecting the spread and skewness helps us see whether values are symmetric or if there is a skewed tail "
                f"that should be checked for outliers in pre-processing."
            )

    # 2.3 Scatter Plot
    st.markdown("---")
    st.subheader("2.3 Scatter Plot Coloured by Target Class")

    col_sc1, col_sc2 = st.columns(2)
    with col_sc1:
        x_var = st.selectbox("X-axis variable:", num_cols, index=5)
    with col_sc2:
        y_var = st.selectbox("Y-axis variable:", num_cols, index=4)

    col_s1, col_s2 = st.columns([3, 2])
    with col_s1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(x=x_var, y=y_var, hue="Delivery_Status", data=df_vis, alpha=0.6, s=25, ax=ax)
        ax.set_title(f"Scatter Plot: {x_var} vs {y_var}")
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        st.pyplot(fig)

    with col_s2:
        st.markdown("**Explanation:**")
        if (x_var == "Weight_in_gms" and y_var == "Discount_offered") or (x_var == "Discount_offered" and y_var == "Weight_in_gms"):
            st.write(
                "This scatter plot shows package weight and discount rate together, coloured by delivery status. "
                "Every single point with `Discount_offered > 10%` belongs to the delayed group (`1 - Delayed`), and most of these "
                "high-discount items weigh less than 4,000g. On-time orders (`0 - On Time`) are concentrated where discount is "
                "10% or less and weight is between 4,000g and 6,000g, creating clear non-linear regions for a tree-based model."
            )
        else:
            r_val = df[[x_var, y_var]].corr().iloc[0, 1]
            st.write(
                f"This scatter plot plots `{x_var}` against `{y_var}` (correlation r = `{r_val:.2f}`) coloured by target class. "
                "Looking at how the two colours mix or separate helps us check whether there are visible clusters or outliers "
                "that distinguish delayed shipments from on-time ones."
            )


# ------------------------------
# TAB 3 - Data Pre-processing
# ------------------------------
with tab3:
    st.header("3. Data Pre-processing")
    st.info(
        "**Data Leakage Note:** In Tab 3 we show our pre-processing checks and before/after tables on the dataset "
        "for exploration. In **Tab 5** and **Tab 6**, encoding is placed inside a `scikit-learn` `Pipeline` and fitted "
        "**on the training set (`X_train`) only** so no information leaks from the test set."
    )

    # 3.1 Missing values & ID removal
    st.markdown("---")
    st.subheader("3.1 Missing Values Check & Dropping ID")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values
        })
        st.dataframe(missing_df, hide_index=True)

    with col_m2:
        dup_rows = int(df.drop(columns=["ID"]).duplicated().sum())
        st.write(f"- **Missing values in dataset:** `0`")
        st.write(f"- **Duplicate rows (excluding ID):** `{dup_rows}`")
        st.success("The dataset has **no missing values** and **no duplicate rows**, so no imputation is needed.")
        st.write("We also drop the `ID` column before modelling because it is just a row number (`1` to `10999`).")

        id_table = pd.DataFrame({
            "Step": ["Before dropping ID", "After dropping ID"],
            "Shape": [f"{df.shape[0]} x {df.shape[1]}", f"{df.shape[0]} x {df.shape[1] - 1}"],
            "Sample Columns": [
                ", ".join(df.columns[:4]),
                ", ".join(df.drop(columns=["ID"]).columns[:4])
            ]
        })
        st.table(id_table)

    # 3.2 Correlation Analysis + Heatmap
    st.markdown("---")
    st.subheader("3.2 Correlation Analysis & Heatmap")

    corr_matrix = df[num_cols + [target_col]].corr()

    col_c1, col_c2 = st.columns([3, 2])
    with col_c1:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax)
        ax.set_title("Pearson Correlation Heatmap (Numeric Features & Target)")
        st.pyplot(fig)

    with col_c2:
        st.markdown("**Interpretation:**")
        st.write(
            "- **Correlation with Target:** `Discount_offered` has the highest positive correlation with `Reached.on.Time_Y.N` "
            "(`0.40`), and `Weight_in_gms` has a negative correlation (`-0.27`).\n"
            "- **Between Predictors:** The strongest correlation between two predictors is `-0.38` (`Weight_in_gms` and `Discount_offered`) "
            "followed by `0.32` (`Customer_care_calls` and `Cost_of_the_Product`).\n"
            "- Since no predictor pair is highly correlated (for example `|r| > 0.80`), there are no redundant numeric features to drop."
        )

    # 3.3 Outlier Detection (IQR)
    st.markdown("---")
    st.subheader("3.3 Outlier Detection with IQR Method")
    st.write("We check numeric columns using the IQR rule (`Lower = Q1 - 1.5 * IQR`, `Upper = Q3 + 1.5 * IQR`).")

    iqr_list = []
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        iqr_list.append({
            "Column": col,
            "Q1": round(Q1, 2),
            "Q3": round(Q3, 2),
            "IQR": round(IQR, 2),
            "Lower Bound": round(lower_bound, 2),
            "Upper Bound": round(upper_bound, 2),
            "Outlier Count": len(outliers)
        })
    st.dataframe(pd.DataFrame(iqr_list), hide_index=True)

    Q1_d = df["Discount_offered"].quantile(0.25)
    Q3_d = df["Discount_offered"].quantile(0.75)
    upper_d = Q3_d + 1.5 * (Q3_d - Q1_d)
    discount_capped = df["Discount_offered"].clip(upper=upper_d)

    col_o1, col_o2 = st.columns(2)
    with col_o1:
        st.markdown("**Before vs. After Upper IQR Capping (`Discount_offered`):**")
        cap_table = pd.DataFrame({
            "Metric": ["Min", "Q1", "Median", "Mean", "Q3", "Max"],
            "Before (Original)": [
                df["Discount_offered"].min(),
                Q1_d,
                df["Discount_offered"].median(),
                round(df["Discount_offered"].mean(), 2),
                Q3_d,
                df["Discount_offered"].max()
            ],
            "After Capping at 19.5%": [
                discount_capped.min(),
                discount_capped.quantile(0.25),
                discount_capped.median(),
                round(discount_capped.mean(), 2),
                discount_capped.quantile(0.75),
                discount_capped.max()
            ]
        })
        st.table(cap_table)

    with col_o2:
        st.markdown("**Why We Keep These Values:**")
        st.write(
            "`Discount_offered` (2,209 values above 19.5%) and `Prior_purchases` (1,003 values above 5.5) appear as "
            "outliers because both distributions are right-skewed. However, discounts up to 65% during sales campaigns "
            "and customers with 6-10 prior purchases are **real e-commerce records**, not measurement errors.\n\n"
            "Also, high discounts strongly indicate delayed shipments, and **Random Forest** is not sensitive to extreme values, "
            "so keeping them preserves useful signal instead of losing ~20% of the rows."
        )

    # 3.4 Discretization (Binning)
    st.markdown("---")
    st.subheader("3.4 Data Discretization (Binning) on Package Weight")
    st.write(
        "Using `pd.cut()` with fixed domain intervals, we group `Weight_in_gms` into three package weight tiers "
        "(`Light`, `Medium`, `Heavy`) to compare delay rates across shipment sizes."
    )

    df_bins = df[["Weight_in_gms", target_col]].copy()
    df_bins["Weight_Group"] = pd.cut(
        df_bins["Weight_in_gms"],
        bins=[1000, 2500, 4500, 8000],
        labels=["Light (1000-2500g)", "Medium (2500-4500g)", "Heavy (4500g+)"]
    )

    col_bin1, col_bin2 = st.columns(2)
    with col_bin1:
        st.markdown("**Before & After Binning (First 8 Rows):**")
        st.dataframe(df_bins[["Weight_in_gms", "Weight_Group"]].head(8), hide_index=True)

    with col_bin2:
        st.markdown("**Count and Delay Rate by Weight Group:**")
        grp_counts = df_bins["Weight_Group"].value_counts(sort=False)
        grp_rates = (df_bins.groupby("Weight_Group", observed=True)[target_col].mean() * 100).round(2)
        bin_table = pd.DataFrame({
            "Weight Group": grp_counts.index.astype(str),
            "Order Count": grp_counts.values,
            "Delay Rate (%)": grp_rates.values
        })
        st.table(bin_table)
        st.caption("Heavy packages (4500g+) have a much lower delay rate (42.32%) than Light (71.71%) and Medium (70.96%) packages.")

    # 3.5 Categorical Encoding
    st.markdown("---")
    st.subheader("3.5 Encoding of Categorical Variables")
    st.write(
        "Because `scikit-learn` models require numeric features, we apply **One-Hot Encoding** (`drop='first'`) "
        "to the 4 categorical columns (`Warehouse_block`, `Mode_of_Shipment`, `Product_importance`, `Gender`)."
    )

    encoded_sample = pd.get_dummies(df[predictor_cols].head(5), columns=cat_cols, drop_first=True, dtype=int)

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("**Before Encoding (4 Text Columns):**")
        st.dataframe(df[cat_cols].head(5), hide_index=True)
    with col_e2:
        dummy_cols = [c for c in encoded_sample.columns if c not in num_cols]
        st.markdown(f"**After One-Hot Encoding ({len(dummy_cols)} Binary Columns):**")
        st.dataframe(encoded_sample[dummy_cols].head(5), hide_index=True)

    # 3.6 Scale Check
    st.markdown("---")
    st.subheader("3.6 Scale Check & Normalization Decision")

    scale_summary = df[num_cols].agg(["min", "max", "mean", "std"]).T.round(2)
    scale_summary["Range"] = (scale_summary["max"] - scale_summary["min"]).round(2)
    scale_summary = scale_summary.reset_index().rename(columns={"index": "Feature"})

    col_sk1, col_sk2 = st.columns([3, 2])
    with col_sk1:
        st.dataframe(scale_summary, hide_index=True)
    with col_sk2:
        st.warning(
            "**Decision: Normalization is NOT needed for our Tab 5 model.**\n\n"
            "The numeric features have very different scales: `Weight_in_gms` ranges from `1,001` to `7,846`, "
            "while `Customer_rating` is between `1` and `5`.\n\n"
            "If we used **k-NN**, scaling (`StandardScaler` or `MinMaxScaler`) would be mandatory because k-NN measures distances. "
            "However, since we chose **Random Forest** in Tab 5, tree splits check thresholds on one variable at a time and are "
            "not affected by different feature scales."
        )


# ------------------------------
# TAB 4 - Feature Importance & Selection
# ------------------------------
with tab4:
    st.header("4. Feature Importance & Selection")
    st.write(
        "All feature importance and selection scores below are computed **on the 80% training set (`X_train`) only** "
        "after splitting (`random_state=42, stratify=y`) so there is no data leakage."
    )

    rf_imp_df, chi2_df, top5_features, full_acc, top5_acc = get_feature_rankings(df)

    st.write(
        "We applied two techniques from class that suit mixed numeric and encoded categorical data: "
        "**Random Forest Feature Importance** (embedded tree method) and the **Chi-Squared (`chi2`) Test** "
        "(filter method applied after `[0, 1]` `MinMaxScaler` on `X_train`)."
    )

    col_f1, col_f2 = st.columns(2)

    with col_f1:
        st.subheader("4.1 Random Forest Feature Importance")
        rf_show = rf_imp_df.copy()
        rf_show["Importance"] = rf_show["Importance"].round(4)
        st.dataframe(rf_show, hide_index=True)

        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        rf_sorted = rf_imp_df.sort_values(by="Importance", ascending=True)
        ax.barh(rf_sorted["Feature"], rf_sorted["Importance"], color="seagreen")
        ax.set_xlabel("Feature Importance")
        ax.set_title("Random Forest Importances (Training Set)")
        st.pyplot(fig)

    with col_f2:
        st.subheader("4.2 Chi-Squared (`chi2`) Test")
        chi_show = chi2_df.copy()
        chi_show["Chi2_Score"] = chi_show["Chi2_Score"].round(2)
        chi_show["p_value"] = chi_show["p_value"].round(5)
        st.dataframe(chi_show, hide_index=True)

        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        chi_sorted = chi2_df.sort_values(by="Chi2_Score", ascending=True)
        ax.barh(chi_sorted["Feature"], chi_sorted["Chi2_Score"], color="steelblue")
        ax.set_xlabel("Chi2 Score")
        ax.set_title("Chi-Squared Scores (Training Set)")
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("4.3 Interpretation of the Rankings")
    st.write(
        """
        - **Most Important Predictors:** Both techniques clearly agree that **`Discount_offered`** (#1) and **`Weight_in_gms`** (#2)
          are by far the strongest predictors of shipment delay. In Random Forest they make up over 85% of total importance
          (`0.537` and `0.315`), and in Chi-Squared they have the highest scores (`460.07` and `89.18`, `p < 0.0001`).
        - **Moderate Predictors:** `Prior_purchases`, `Cost_of_the_Product`, and `Customer_care_calls` rank 3rd to 5th in both methods
          with smaller but statistically significant contributions (`p < 0.05`).
        - **Least Important Predictors:** `Gender`, `Warehouse_block`, `Mode_of_Shipment`, and `Customer_rating` have very low scores
          (`p > 0.15` in Chi-Squared). This matches what we observed in Tab 2: campaign discounts and package weight drive delays
          regardless of warehouse block or customer gender.
        """
    )

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("Top-5 Selected Features vs. Full Feature Set")
        sel_df = pd.DataFrame({
            "Model Input": [
                "All 14 Encoded Features (10 Predictors)",
                f"Top-5 Features ({', '.join(top5_features)})"
            ],
            "Test Accuracy (%)": [round(full_acc * 100, 2), round(top5_acc * 100, 2)],
            "Test Error Rate (%)": [round((1 - full_acc) * 100, 2), round((1 - top5_acc) * 100, 2)]
        })
        st.table(sel_df)
        st.write(
            f"Using only the **Top-5 features** gives **{top5_acc * 100:.2f}%** accuracy compared to **{full_acc * 100:.2f}%** "
            "with all features, showing that dropping weak dummy variables slightly reduces overfitting. In Tab 5 & Tab 6 "
            "we keep all 10 input variables in the Pipeline (with `max_depth=6` to control overfitting) so users can test full order profiles."
        )

    with col_s2:
        st.subheader("Note on PCA")
        st.write(
            "PCA is optional and mainly helpful when there are many strongly correlated numeric columns. "
            "Since our dataset only has 6 numeric predictors with low-to-moderate correlations (`max |r| = 0.38` in Tab 3), "
            "applying PCA would make clear variables like weight and discount harder to interpret without helping accuracy."
        )


# ------------------------------
# TAB 5 - Classification Model
# ------------------------------
with tab5:
    st.header("5. Classification Model")

    col_m_left, col_m_right = st.columns([2, 1])

    with col_m_left:
        st.subheader("Model Choice: Why Random Forest?")
        st.write(
            """
            We trained our classifier using **Random Forest (`RandomForestClassifier`)** instead of k-NN for three reasons:
            1. **Captures Threshold Patterns:** As seen in Tab 2, delays follow clear threshold rules (such as `Discount_offered > 10%`
               and weight differences around `4,000g`), which tree splits model very naturally.
            2. **Handles Mixed Features Well:** With 6 numeric variables and 4 one-hot encoded categorical variables,
               distance calculations in k-NN get noisy, whereas Random Forest focuses on the most informative features.
            3. **No Scaling Needed & Less Overfitting:** As explained in our **Tab 3 Scale Check**, Random Forest does not need
               feature normalization, and combining 100 trees with `max_depth=6` balances bias and variance.
            """
        )

        st.subheader("Train/Test Split & Leakage-Free Pipeline")
        st.write(
            f"- **Split:** 80% training (`{len(X_train)}` rows) and 20% test (`{len(X_test)}` rows) with `stratify=y` and `random_state=42`.\n"
            "- **No Data Leakage:** `OneHotEncoder(drop='first', handle_unknown='ignore')` is fitted inside a `Pipeline` on `X_train` only, "
            "and then applied unchanged to `X_test` and to the user's input in Tab 6."
        )

        st.code(
            """X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("num", "passthrough", num_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42))
])

model.fit(X_train, y_train)     # fitted on training set only
y_pred = model.predict(X_test)""",
            language="python"
        )

    with col_m_right:
        st.subheader("Test Set Results")
        st.success(f"**Accuracy:** `{test_acc * 100:.2f}%`")
        st.error(f"**Error Rate (1 - Accuracy):** `{test_err * 100:.2f}%`")

        st.markdown("**Confusion Matrix (Test Set):**")
        fig, ax = plt.subplots(figsize=(4.5, 3.6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Pred 0 (On Time)", "Pred 1 (Delayed)"],
            yticklabels=["Actual 0 (On Time)", "Actual 1 (Delayed)"],
            cbar=False,
            ax=ax
        )
        ax.set_title("Confusion Matrix (n = 2,200)")
        st.pyplot(fig)

        st.caption(
            "Note on performance: High-discount orders (>10%) are predicted as delayed with very high precision, while "
            "low-discount orders (<=10%) have natural class overlap because external transit factors (traffic, weather) "
            "are not recorded in the dataset, giving an honest ~67.6% accuracy."
        )


# ------------------------------
# TAB 6 - Make a Prediction
# ------------------------------
with tab6:
    st.header("6. Make a Prediction")
    st.write(
        "Fill in the shipment details below and click **Predict**. The input is passed directly to `model.predict()` "
        "so the same training-fitted pre-processing steps are applied automatically."
    )

    col_in, col_out = st.columns([2, 1])

    with col_in:
        with st.form("prediction_form"):
            st.subheader("Enter Order Information")
            c1, c2 = st.columns(2)

            with c1:
                in_warehouse = st.selectbox("Warehouse Block", ["A", "B", "C", "D", "F"], index=4)
                in_mode = st.selectbox("Mode of Shipment", ["Ship", "Flight", "Road"], index=0)
                in_importance = st.selectbox("Product Importance", ["low", "medium", "high"], index=0)
                in_gender = st.selectbox("Customer Gender", ["F", "M"], index=0)
                in_calls = st.slider("Customer Care Calls", min_value=2, max_value=7, value=4)

            with c2:
                in_rating = st.slider("Customer Rating (1-5)", min_value=1, max_value=5, value=3)
                in_cost = st.number_input("Cost of the Product (USD)", min_value=50, max_value=500, value=210, step=5)
                in_prior = st.slider("Prior Purchases", min_value=2, max_value=10, value=3)
                in_discount = st.slider("Discount Offered (%)", min_value=1, max_value=65, value=8)
                in_weight = st.number_input("Weight in Grams", min_value=500, max_value=10000, value=4800, step=100)

            predict_btn = st.form_submit_button("Predict")

    with col_out:
        st.subheader("Model Reliability")
        st.info(
            f"**Model Test Accuracy:** `{test_acc * 100:.2f}%`\n\n"
            f"**Model Error Rate:** `{test_err * 100:.2f}%`"
        )

        st.subheader("Prediction Result")
        if predict_btn:
            input_df = pd.DataFrame([{
                "Warehouse_block": in_warehouse,
                "Mode_of_Shipment": in_mode,
                "Product_importance": in_importance,
                "Gender": in_gender,
                "Customer_care_calls": in_calls,
                "Customer_rating": in_rating,
                "Cost_of_the_Product": in_cost,
                "Prior_purchases": in_prior,
                "Discount_offered": in_discount,
                "Weight_in_gms": in_weight
            }])

            pred = int(model.predict(input_df)[0])
            probs = model.predict_proba(input_df)[0]

            if pred == 1:
                st.warning("**Prediction: 1 - Delayed (Not Reached on Time)**")
            else:
                st.success("**Prediction: 0 - Reached on Time**")

            prob_table = pd.DataFrame({
                "Class": ["0 - Reached on Time", "1 - Delayed"],
                "Probability": [f"{probs[0] * 100:.1f}%", f"{probs[1] * 100:.1f}%"]
            })
            st.table(prob_table)
        else:
            st.write("Click **Predict** after entering the values on the left.")
