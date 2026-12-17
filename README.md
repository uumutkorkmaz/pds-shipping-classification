# E-Commerce Shipment Delay Classification App

**Course:** YBSB3003 - Programming for Data Science (Istanbul University, MIS)  
**Student Name & Number:** Umut Korkmaz - `0515230013`  
**GitHub Repository:** [https://github.com/uumutkorkmaz/pds-shipping-classification](https://github.com/uumutkorkmaz/pds-shipping-classification)  
**Deployed Streamlit App:** [https://pds-shipping-classification.streamlit.app/](https://pds-shipping-classification.streamlit.app/)

---

## 1. Project Overview & Motivation

This Streamlit web application walks through an end-to-end classification workflow to predict whether an e-commerce customer order will be delivered on time (`0`) or delayed (`1`).

Late shipments are a major operational challenge in online retail and logistics, affecting customer satisfaction, support call volumes, and carrier planning. In addition to the course requirements, I chose this problem to gather practical domain insights for **LogiMatch**, a digital freight brokerage platform I am developing to match shippers and road carriers. Understanding how parcel weight, transport mode, warehouse blocks, and promotional discount surges influence delivery delays helps inform real-world shipment risk estimation.

### Application Structure (6 Tabs)
1. **Tab 1 - Data Overview:** Problem relevance, dataset structure, row/target/predictor descriptions, interactive raw data preview, data types, `describe(include="all")` summary, and target class distribution.
2. **Tab 2 - Data Visualization:** Interactive **Box Plots**, **Histograms (with KDE)**, and **Scatter Plots** comparing numeric predictors across delivery classes, with interpretations beside each chart.
3. **Tab 3 - Data Pre-processing:** Explicit missing-value & duplicate checks, `ID` removal, Pearson correlation heatmap, IQR outlier detection (`Discount_offered` & `Prior_purchases`), fixed-interval weight binning (`pd.cut`), One-Hot Encoding demonstration, and a **Scale Check** explaining why normalization is not required for Random Forest.
4. **Tab 4 - Feature Importance & Selection:** Leakage-free **Random Forest Feature Importance** and **Chi-Squared (`chi2`) Test** computed strictly on the training set, plus a Top-5 vs. Full feature accuracy comparison and justification for omitting PCA.
5. **Tab 5 - Classification Model:** Stratified 80/20 train-test split and a leakage-free `scikit-learn` `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`), displaying test set **Accuracy** and **Error Rate (`1 - Accuracy`)** alongside the confusion matrix.
6. **Tab 6 - Make a Prediction:** User input form (`st.form`) passing new order attributes directly through the trained `Pipeline` to predict delivery status and class probabilities while keeping model accuracy and error visible.

---

## 2. Dataset Description & Source

- **Dataset Title:** Customer Analytics / E-Commerce Shipping Data
- **Owner / Creator:** Prachi Gopalani
- **Source Link:** [https://www.kaggle.com/datasets/prachi13/customer-analytics](https://www.kaggle.com/datasets/prachi13/customer-analytics)
- **License:** Publicly available dataset on Kaggle (used strictly for academic/educational purposes; contains anonymised order records with no personally identifiable information).
- **Size:** `10,999` observations (rows) and `12` attributes (`1` ID column, `10` predictive features, and `1` binary target column `Reached.on.Time_Y.N` where `1` = Not Reached on Time / Delayed and `0` = Reached on Time).

---

## 3. Repository Structure & Running Locally

```text
pds-shipping-classification/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── ecommerce_shipping.csv
```

To run the application locally on your computer:

1. Clone this repository:
   ```bash
   git clone https://github.com/uumutkorkmaz/pds-shipping-classification.git
   cd pds-shipping-classification
   ```
2. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

---

## 4. References

1. **Dataset:** Gopalani, P. (2021). *Customer Analytics (E-Commerce Shipping Data)* [Data set]. Kaggle. https://www.kaggle.com/datasets/prachi13/customer-analytics
2. **Course Materials:** Kartal, E. (2026). *YBSB3003 - Programming for Data Science Lecture Notes & Lab Scripts (Data Visualization, Data Preprocessing, Feature Selection Methods, Building Interactive Web Apps with Python)*. Istanbul University, Department of MIS.
3. **Textbook Reference:** Balaban, M. E., & Kartal, E. (2018). *Veri Madenciliği ve Makine Öğrenmesi Temel Algoritmaları ve R Dili ile Uygulamaları* (2nd ed.). Çağlayan Kitabevi.
4. **Scikit-learn Documentation:** *ColumnTransformer with Mixed Types & Pipelines*. https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html
5. **Streamlit Documentation:** *API Reference (`st.tabs`, `st.columns`, `st.form`, `st.cache_data`, `st.cache_resource`)*. https://docs.streamlit.io

---

## 5. AI Use Statement

In accordance with the course academic integrity guidelines, AI tools (**Claude / Gemini**) were used strictly as a helper assistant during specific parts of this project:

- **Where AI was used:**
  1. **Brainstorming & Analysis Ideas:** Discussing which visualizations and pre-processing steps would tell the most meaningful logistics story for this dataset (such as grouping `Weight_in_gms` into light/medium/heavy package tiers with `pd.cut` and deciding whether to keep valid high-discount outliers).
  2. **Understanding Functions & Debugging:** Checking `scikit-learn` syntax for combining `ColumnTransformer` and `OneHotEncoder(handle_unknown="ignore")` inside a `Pipeline` without data leakage, and resolving a PyArrow mixed-type warning when displaying `df.describe(include="all")` in Streamlit.
  3. **Interpreting Model Results & Hyperparameters:** Discussing why the test accuracy settles around 67.6% (due to natural class overlap among low-discount orders caused by unrecorded external factors like traffic or weather) and how setting `max_depth=6` in Random Forest helps limit overfitting.
  4. **Streamlit Layout, README Formatting & English Translation:** Getting small examples for `st.tabs`, `st.columns` proportions, and `st.form` alignment; organizing the `README.md` headings, directory tree, and reference formatting; and translating/proofreading my explanations into clear English.
- **How outputs were verified:** Rather than copying suggestions blindly, I ran and tested every step locally with `streamlit run app.py`. I manually cross-checked all summary statistics (`describe()`), IQR outlier counts, correlation values, Chi-Squared scores/p-values, Random Forest importances, test accuracy (`67.59%`), and error rate (`32.41%`) against the raw dataset (`10,999` rows), and verified Tab 6 predictions with contrasting test cases (such as high-discount campaign orders vs. heavy low-discount orders).
- **Ownership:** Selecting the dataset, framing the problem around my **LogiMatch** project, and deciding which charts, pre-processing steps, and classification algorithm to use are entirely my own decisions. AI was only used as a supporting tool for technical issues, brainstorming, text organization, and English translation.
