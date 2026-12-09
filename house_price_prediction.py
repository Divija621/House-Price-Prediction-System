
import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================
# 1. PROJECT DATASET CREATION
# =====================================

@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 2000

    area = np.random.randint(500, 4001, n)
    bedrooms = np.random.randint(1, 7, n)
    bathrooms = np.random.randint(1, 5, n)
    age = np.random.randint(0, 41, n)
    location_score = np.random.randint(1, 11, n)
    parking = np.random.randint(0, 4, n)

    noise = np.random.normal(0, 250000, n)

    price = (
        area * 4500
        + bedrooms * 350000
        + bathrooms * 250000
        - age * 25000
        + location_score * 500000
        + parking * 150000
        + noise
    )

    price = np.maximum(price, 500000)

    df = pd.DataFrame({
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "location_score": location_score,
        "parking": parking,
        "price": price.round(0)
    })

    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/house_data.csv", index=False)

    X = df.drop("price", axis=1)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions)
    }

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        {"model": model, "features": list(X.columns)},
        "models/house_price_model.pkl"
    )

    return model, list(X.columns), metrics, df


# =====================================
# 2. STREAMLIT APPLICATION
# =====================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

st.title("🏡 House Price Prediction System")
st.write(
    "Machine Learning application using Linear Regression "
    "to estimate house prices."
)

st.info(
    "This educational project uses a synthetic sample housing dataset. "
    "Predictions are not actual market valuations."
)

with st.spinner("Training the Machine Learning model..."):
    model, features, metrics, df = train_model()

st.success("Machine Learning model is ready!")

# =====================================
# 3. DATASET OVERVIEW
# =====================================

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Houses", len(df))
col2.metric("Features", len(features))
col3.metric("Average Price", f"₹{df['price'].mean():,.0f}")

with st.expander("View Dataset"):
    st.dataframe(df.head(20), use_container_width=True)

with st.expander("Dataset Statistics"):
    st.dataframe(df.describe(), use_container_width=True)

st.subheader("House Price Distribution")
st.bar_chart(df["price"].head(30))

# =====================================
# 4. MODEL EVALUATION
# =====================================

st.header("🤖 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"₹{metrics['MAE']:,.0f}")
col2.metric("RMSE", f"₹{metrics['RMSE']:,.0f}")
col3.metric("R² Score", f"{metrics['R2']:.4f}")

st.caption(
    "MAE and RMSE measure prediction errors. "
    "R² measures how well the model explains variation in test prices."
)

# =====================================
# 5. HOUSE PRICE PREDICTION
# =====================================

st.header("🏠 Predict Your House Price")

with st.form("house_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input(
            "House Area (sq. ft.)",
            min_value=500,
            max_value=4000,
            value=1500,
            step=100
        )

        bedrooms = st.selectbox(
            "Number of Bedrooms",
            [1, 2, 3, 4, 5, 6],
            index=2
        )

        bathrooms = st.selectbox(
            "Number of Bathrooms",
            [1, 2, 3, 4],
            index=1
        )

    with col2:
        age = st.slider(
            "House Age (years)",
            0, 40, 5
        )

        location_score = st.slider(
            "Location Score",
            1, 10, 7,
            help="1 = Low, 10 = High"
        )

        parking = st.selectbox(
            "Parking Spaces",
            [0, 1, 2, 3],
            index=1
        )

    submitted = st.form_submit_button(
        "🔍 Predict House Price",
        use_container_width=True
    )

    if submitted:
        input_data = pd.DataFrame([{
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age": age,
            "location_score": location_score,
            "parking": parking
        }])[features]

        prediction = model.predict(input_data)[0]

        st.session_state["prediction"] = prediction

if "prediction" in st.session_state:
    st.success("Prediction Completed Successfully!")

    st.metric(
        "Estimated House Price",
        f"₹ {st.session_state['prediction']:,.0f}"
    )

# =====================================
# 6. PROJECT INFORMATION
# =====================================

st.divider()

st.header("ℹ️ About This Project")

st.write("""
This project demonstrates an end-to-end Machine Learning workflow.

**Technologies Used:**
- Python
- Pandas and NumPy
- Scikit-learn
- Linear Regression
- Streamlit
- Joblib

**Project Steps:**
1. Dataset creation and cleaning
2. Exploratory data analysis
3. Training and testing split
4. Linear Regression model training
5. Model evaluation
6. Model saving
7. Interactive house price prediction
""")

st.caption("Developed as part of an AI & ML internship project.")
