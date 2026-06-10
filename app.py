import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
import pathlib

st.set_page_config(page_title="Healthcare Cost Analysis", layout="centered")

st.sidebar.title("Healthcare Insurance Costs")
page = st.sidebar.selectbox("Select Page", ["Introduction", "Visualization", "Prediction"])

local = pathlib.Path(__file__).parent / "insurance.csv"
if local.exists():
    df = pd.read_csv(local)
else:
    df = pd.read_csv(
        "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
    )

# ─── PAGE 1: INTRODUCTION ────────────────────────────────────────────────────
if page == "Introduction":
    st.subheader("01 Introduction")

    st.markdown("##### About the Dataset")
    st.write(
        "This dataset contains medical insurance records for 1,338 individuals across the United States. "
        "It includes personal attributes such as age, BMI, smoking status, number of dependents, and region, "
        "along with the annual insurance charges billed to each individual. "
        "The goal is to understand what factors drive healthcare costs and build a model that can predict them."
    )

    st.markdown("##### The Problem We Are Solving")
    st.write(
        "Insurance companies need accurate ways to price their policies. "
        "Overcharging drives customers away while undercharging leads to financial losses. "
        "By identifying the key drivers of medical costs, we can build a fairer and more "
        "transparent pricing model using linear regression."
    )

    st.markdown("---")

    # 1. Data preview
    st.markdown("##### Data Preview")
    rows = st.slider("Number of rows to display", 5, 50, 10)
    st.dataframe(df.head(rows), use_container_width=True)

    st.markdown("---")

    # 2. Missing values
    st.markdown("##### Missing Values")
    missing = df.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Count"]
    st.dataframe(missing, hide_index=True, use_container_width=True)
    if df.isnull().sum().sum() == 0:
        st.success("No missing values found in the dataset.")
    else:
        st.warning("Missing values detected. See table above.")

    st.markdown("---")

    # 3. Dataset completeness
    st.markdown("##### Dataset Completeness")
    total_cells = df.shape[0] * df.shape[1]
    filled_cells = total_cells - df.isnull().sum().sum()
    completeness = (filled_cells / total_cells) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]}")
    c3.metric("Total Cells", f"{total_cells:,}")
    c4.metric("Completeness", f"{completeness:.1f}%")

    st.markdown("---")

    # 4. Summary statistics
    st.markdown("##### Summary Statistics")
    if st.button("Show Statistics Table"):
        st.dataframe(df.describe(), use_container_width=True)

    st.markdown("---")

    # 5. Column overview
    st.markdown("##### Column Overview")
    col_info = pd.DataFrame({
        "Column": ["age", "sex", "bmi", "children", "smoker", "region", "charges"],
        "Type": ["Numeric", "Categorical", "Numeric", "Numeric", "Categorical", "Categorical", "Numeric"],
        "Description": [
            "Age of the primary policyholder",
            "Biological sex of the policyholder",
            "Body Mass Index",
            "Number of dependents covered",
            "Whether the policyholder smokes",
            "Residential region in the US",
            "Annual medical charges billed in USD",
        ],
    })
    st.dataframe(col_info, hide_index=True, use_container_width=True)


# ─── PAGE 2: VISUALIZATION ───────────────────────────────────────────────────
elif page == "Visualization":
    st.subheader("02 Visualization")

    df_num = df.copy()
    df_num["smoker"] = (df_num["smoker"] == "yes").astype(int)
    df_num["sex"] = (df_num["sex"] == "male").astype(int)

    col_x = st.selectbox("Select X axis variable", df.columns, index=0)
    col_y = st.selectbox("Select Y axis variable", df.columns, index=6)

    tab1, tab2, tab3, tab4 = st.tabs(["Distribution", "Scatter Plot", "Correlation Heatmap", "Box Plot"])

    with tab1:
        st.markdown("##### Distribution of Selected Variable")
        fig, ax = plt.subplots(figsize=(9, 4))
        if df[col_x].dtype == object:
            counts = df[col_x].value_counts()
            ax.bar(counts.index, counts.values, color="steelblue", edgecolor="white")
            ax.set_xlabel(col_x)
            ax.set_ylabel("Count")
        else:
            ax.hist(df[col_x], bins=35, color="steelblue", edgecolor="white")
            ax.set_xlabel(col_x)
            ax.set_ylabel("Frequency")
            ax.axvline(
                df[col_x].mean(), color="tomato", linestyle="dashed", linewidth=1.5,
                label=f"Mean  {df[col_x].mean():.1f}"
            )
            ax.legend(frameon=False)
        ax.set_title(f"Distribution of {col_x}", fontsize=13, pad=12)
        sns.despine()
        st.pyplot(fig)
        plt.close()
        if df[col_x].dtype != object:
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean", f"{df[col_x].mean():.2f}")
            m2.metric("Median", f"{df[col_x].median():.2f}")
            m3.metric("Std Dev", f"{df[col_x].std():.2f}")

    with tab2:
        st.markdown("##### Scatter Plot")
        if df[col_x].dtype == object or df[col_y].dtype == object:
            st.warning("Please select numeric columns for the scatter plot.")
        else:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.scatter(df[col_x], df[col_y], alpha=0.45, s=22, color="steelblue")
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
            ax.set_title(f"{col_x} vs {col_y}", fontsize=13, pad=12)
            sns.despine()
            st.pyplot(fig)
            plt.close()

    with tab3:
        st.markdown("##### Correlation Matrix")
        numeric_cols = df_num.select_dtypes(include=np.number)
        fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            numeric_cols.corr(), annot=True, fmt=".2f",
            cmap="RdYlBu_r", linewidths=0.5,
            ax=ax_corr, square=True, cbar_kws={"shrink": 0.8}
        )
        ax_corr.set_title("Feature Correlation Matrix", fontsize=13, pad=12)
        st.pyplot(fig_corr)
        plt.close()
        st.write(
            "Smoker status has the strongest correlation with charges at 0.79. "
            "Age and BMI also show positive relationships with cost, "
            "while sex and number of children have minimal impact."
        )

    with tab4:
        st.markdown("##### Box Plot")
        cat_col = st.selectbox("Select category", ["smoker", "region", "sex", "children"], key="box_cat")
        num_col = st.selectbox(
            "Select numeric variable", df.select_dtypes(include=np.number).columns, key="box_num"
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        palette_box = sns.color_palette("Set2", n_colors=df[cat_col].nunique())
        sns.boxplot(x=cat_col, y=num_col, data=df, palette=palette_box, ax=ax, linewidth=1.2)
        ax.set_title(f"{num_col} by {cat_col}", fontsize=13, pad=12)
        ax.set_xlabel(cat_col)
        ax.set_ylabel(num_col)
        sns.despine()
        st.pyplot(fig)
        plt.close()


# ─── PAGE 3: PREDICTION ──────────────────────────────────────────────────────
elif page == "Prediction":
    st.subheader("03 Prediction with Linear Regression")

    # Encode categorical columns — fit on full dataset so we can reuse for single-row prediction
    df2 = df.copy()
    le_sex = LabelEncoder().fit(df2["sex"])
    le_smoker = LabelEncoder().fit(df2["smoker"])
    le_region = LabelEncoder().fit(df2["region"])

    df2["sex"] = le_sex.transform(df2["sex"])
    df2["smoker"] = le_smoker.transform(df2["smoker"])
    df2["region"] = le_region.transform(df2["region"])

    features = ["age", "sex", "bmi", "children", "smoker", "region"]
    target = "charges"

    X = df2[features]
    y = df2[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = metrics.mean_absolute_error(y_test, predictions)
    r2 = metrics.r2_score(y_test, predictions)
    mse = metrics.mean_squared_error(y_test, predictions)

    # ── Model Performance ──
    st.markdown("##### Model Performance")
    p1, p2, p3 = st.columns(3)
    p1.metric("Mean Absolute Error", f"${mae:,.0f}")
    p2.metric("R2 Score", f"{r2:.3f}")
    p3.metric("Mean Squared Error", f"{mse:,.0f}")
    st.success(
        f"On average, the model's prediction is off by **${mae:,.2f}**. "
        f"The model explains **{r2 * 100:.1f}%** of the variation in insurance charges."
    )

    st.markdown("---")

    # ── Actual vs Predicted Chart ──
    st.markdown("##### Actual vs Predicted Charges")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_test, predictions, alpha=0.45, color="steelblue", s=20)
    ax.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "--", color="tomato", linewidth=1.8
    )
    ax.set_xlabel("Actual Charges")
    ax.set_ylabel("Predicted Charges")
    ax.set_title("Actual vs Predicted Charges", fontsize=13, pad=12)
    sns.despine()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Feature Coefficients ──
    st.markdown("##### Feature Coefficients")
    coef_df = pd.DataFrame({
        "Feature": features,
        "Coefficient": model.coef_
    }).sort_values("Coefficient", key=abs, ascending=True)

    fig2, ax2 = plt.subplots(figsize=(8, max(3, len(features) * 0.7)))
    colors = ["tomato" if c > 0 else "steelblue" for c in coef_df["Coefficient"]]
    ax2.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Coefficient Value")
    ax2.set_title("Linear Regression Coefficients", fontsize=13, pad=12)
    sns.despine()
    st.pyplot(fig2)
    plt.close()

    st.markdown("---")

    # ── Interactive Prediction ──
    st.markdown("##### Predict Your Insurance Cost")
    st.write(
        "Enter your details below and the model will estimate your annual insurance charges "
        "based on what it learned from the dataset."
    )

    i1, i2 = st.columns(2)
    with i1:
        input_age = st.slider("Age", 18, 70, 30)
        input_bmi = st.slider("BMI", 15.0, 55.0, 27.0, step=0.1)
        input_children = st.selectbox("Number of Children", [0, 1, 2, 3, 4, 5])
    with i2:
        input_sex = st.selectbox("Sex", ["female", "male"])
        input_smoker = st.selectbox("Smoker", ["no", "yes"])
        input_region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    if st.button("Predict Charges"):
        input_data = pd.DataFrame({
            "age": [input_age],
            "sex": [le_sex.transform([input_sex])[0]],
            "bmi": [input_bmi],
            "children": [input_children],
            "smoker": [le_smoker.transform([input_smoker])[0]],
            "region": [le_region.transform([input_region])[0]],
        })
        predicted_charge = model.predict(input_data)[0]
        predicted_charge = max(predicted_charge, 0)

        st.markdown("---")
        st.markdown(f"### Estimated Annual Charge: **${predicted_charge:,.2f}**")
        st.write(
            f"Based on a {input_age}-year-old {input_sex} with a BMI of {input_bmi}, "
            f"{input_children} child(ren), who {'smokes' if input_smoker == 'yes' else 'does not smoke'}, "
            f"living in the {input_region} region."
        )

        # Context: where this sits in the dataset distribution
        low = float(df["charges"].quantile(0.25))
        high = float(df["charges"].quantile(0.75))
        if predicted_charge < low:
            st.info("This estimate is in the lower range of insurance costs in the dataset.")
        elif predicted_charge > high:
            st.warning("This estimate is in the higher range of insurance costs in the dataset.")
        else:
            st.info("This estimate is within the typical middle range of insurance costs in the dataset.")
