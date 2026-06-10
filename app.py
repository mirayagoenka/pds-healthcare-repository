import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="Healthcare Cost Analysis",
    layout="centered",
    page_icon="🏥",
)

st.sidebar.title("Healthcare Insurance Costs 🏥")
page = st.sidebar.selectbox("Select Page", ["Introduction 📘", "Visualization 📊", "Prediction 🤖"])

import pathlib
local = pathlib.Path(__file__).parent / "insurance.csv"
if local.exists():
    df = pd.read_csv(local)
else:
    df = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv")


if page == "Introduction 📘":

    st.subheader("01 Introduction 📘")

    st.markdown("##### About the Dataset")
    st.write(
        "This dataset contains medical insurance records for 1338 individuals across the United States. "
        "It includes personal attributes such as age, BMI, smoking status, number of dependents, and region, "
        "along with the annual insurance charges billed to each individual. "
        "The goal is to understand what factors drive healthcare costs and build a model that can predict them."
    )

    st.markdown("##### The Problem We Are Solving")
    st.write(
        "Insurance companies need accurate ways to price their policies. Overcharging drives customers away "
        "while undercharging leads to financial losses. By identifying the key drivers of medical costs, "
        "we can build a fairer and more transparent pricing model using linear regression."
    )

    st.markdown("##### Data Preview")
    rows = st.slider("Select number of rows to display", 5, 50, 10)
    st.dataframe(df.head(rows))

    st.markdown("##### Missing Values")
    missing = df.isnull().sum()
    st.write(missing)
    if missing.sum() == 0:
        st.success("No missing values found in the dataset")
    else:
        st.warning("Missing values detected")

    st.markdown("##### Summary Statistics")
    if st.button("Show Statistics Table"):
        st.dataframe(df.describe())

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
            "Annual medical charges billed in USD"
        ]
    })
    st.dataframe(col_info, hide_index=True, use_container_width=True)


elif page == "Visualization 📊":

    st.subheader("02 Visualization 📊")

    df_num = df.copy()
    df_num["smoker"] = (df_num["smoker"] == "yes").astype(int)
    df_num["sex"] = (df_num["sex"] == "male").astype(int)

    col_x = st.selectbox("Select X axis variable", df.columns, index=0)
    col_y = st.selectbox("Select Y axis variable", df.columns, index=6)

    tab1, tab2, tab3, tab4 = st.tabs(["Distribution 📉", "Scatter Plot 🔵", "Correlation Heatmap 🔥", "Box Plot 📦"])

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
            ax.axvline(df[col_x].mean(), color="tomato", linestyle="dashed", linewidth=1.5,
                       label=f"Mean  {df[col_x].mean():.1f}")
            ax.legend(frameon=False)
        ax.set_title(f"Distribution of {col_x}", fontsize=13, pad=12)
        sns.despine()
        st.pyplot(fig)
        plt.close()

        if df[col_x].dtype != object:
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean", f"{df[col_x].mean():.2f}")
            c2.metric("Median", f"{df[col_x].median():.2f}")
            c3.metric("Std Dev", f"{df[col_x].std():.2f}")

    with tab2:
        st.markdown("##### Scatter Plot")
        color_by = st.selectbox("Color points by", ["smoker", "sex", "region"], key="color")
        fig, ax = plt.subplots(figsize=(9, 5))
        if df[col_x].dtype == object or df[col_y].dtype == object:
            st.warning("Please select numeric columns for the scatter plot")
        else:
            palette = {"yes": "#E05C5C", "no": "#4A90D9",
                       "male": "#4A90D9", "female": "#E05C5C",
                       "northeast": "#4A90D9", "northwest": "#5CB85C",
                       "southeast": "#E05C5C", "southwest": "#F0AD4E"}
            for val in df[color_by].unique():
                mask = df[color_by] == val
                ax.scatter(
                    df.loc[mask, col_x], df.loc[mask, col_y],
                    label=str(val), alpha=0.55, s=22,
                    color=palette.get(val, "#888888")
                )
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
            ax.set_title(f"{col_x} vs {col_y}", fontsize=13, pad=12)
            ax.legend(title=color_by, frameon=False)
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
            "Smoker has the strongest correlation with charges at 0.79. "
            "Age and BMI also show positive relationships with cost, "
            "while sex and number of children have minimal impact."
        )

    with tab4:
        st.markdown("##### Box Plot")
        cat_col = st.selectbox("Select category", ["smoker", "region", "sex", "children"], key="box_cat")
        num_col = st.selectbox("Select numeric variable", df.select_dtypes(include=np.number).columns, key="box_num")
        fig, ax = plt.subplots(figsize=(9, 5))
        palette_box = sns.color_palette("Set2", n_colors=df[cat_col].nunique())
        sns.boxplot(x=cat_col, y=num_col, data=df, palette=palette_box, ax=ax, linewidth=1.2)
        ax.set_title(f"{num_col} by {cat_col}", fontsize=13, pad=12)
        ax.set_xlabel(cat_col)
        ax.set_ylabel(num_col)
        sns.despine()
        st.pyplot(fig)
        plt.close()


elif page == "Prediction 🤖":

    st.subheader("03 Prediction with Linear Regression 🤖")

    df2 = df.copy()

    le = LabelEncoder()
    df2["sex"] = le.fit_transform(df2["sex"])
    df2["smoker"] = le.fit_transform(df2["smoker"])
    df2["region"] = le.fit_transform(df2["region"])

    list_var = list(df2.columns)

    features_selection = st.sidebar.multiselect(
        "Select Features (X)",
        list_var,
        default=["age", "bmi", "children", "smoker"]
    )

    target_selection = st.sidebar.selectbox(
        "Select Target Variable (Y)",
        list_var,
        index=list_var.index("charges")
    )

    selected_metrics = st.sidebar.multiselect(
        "Metrics to Display",
        ["Mean Squared Error", "Mean Absolute Error", "R2 Score"],
        default=["Mean Absolute Error", "R2 Score"]
    )

    test_size = st.sidebar.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)

    if len(features_selection) == 0:
        st.warning("Please select at least one feature from the sidebar")
    elif target_selection in features_selection:
        st.warning("Target variable cannot also be a feature. Please adjust your selection.")
    else:
        X = df2[features_selection]
        y = df2[target_selection]

        st.markdown("##### Feature Preview")
        st.dataframe(X.head())

        st.markdown("##### Target Preview")
        st.dataframe(y.head())

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        model = LinearRegression()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        st.markdown("##### Model Performance")

        if "Mean Squared Error" in selected_metrics:
            mse = metrics.mean_squared_error(y_test, predictions)
            st.write(f"MSE  {mse:,.2f}")

        if "Mean Absolute Error" in selected_metrics:
            mae = metrics.mean_absolute_error(y_test, predictions)
            st.write(f"MAE  {mae:,.2f}")

        if "R2 Score" in selected_metrics:
            r2 = metrics.r2_score(y_test, predictions)
            st.write(f"R2 Score  {r2:.3f}")

        if "Mean Absolute Error" in selected_metrics:
            mae = metrics.mean_absolute_error(y_test, predictions)
            st.success(f"On average the model prediction is off by  ${np.round(mae, 2)}")

        st.markdown("##### Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(y_test, predictions, alpha=0.45, color="steelblue", s=20)
        ax.plot(
            [y_test.min(), y_test.max()],
            [y_test.min(), y_test.max()],
            "--", color="tomato", linewidth=1.8
        )
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title("Actual vs Predicted Charges", fontsize=13, pad=12)
        sns.despine()
        st.pyplot(fig)
        plt.close()

        st.markdown("##### Feature Coefficients")
        coef_df = pd.DataFrame({
            "Feature": features_selection,
            "Coefficient": model.coef_
        }).sort_values("Coefficient", key=abs, ascending=True)

        fig2, ax2 = plt.subplots(figsize=(8, max(3, len(features_selection) * 0.7)))
        colors = ["tomato" if c > 0 else "steelblue" for c in coef_df["Coefficient"]]
        ax2.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
        ax2.axvline(0, color="black", linewidth=0.8)
        ax2.set_xlabel("Coefficient Value")
        ax2.set_title("Linear Regression Coefficients", fontsize=13, pad=12)
        sns.despine()
        st.pyplot(fig2)
        plt.close()
