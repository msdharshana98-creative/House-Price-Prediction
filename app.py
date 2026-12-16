import streamlit as st
import pandas as pd
import joblib


model = joblib.load("house_price_model.pkl")

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠"
)

st.title("🏠 House Price Analysis and Prediction")

st.write(
    "Enter the housing details to predict "
    "the estimated median house value."
)

st.subheader("Enter House Details")


MedInc = st.number_input(
    "Median Income",
    min_value=0.0,
    value=5.0
)

HouseAge = st.number_input(
    "House Age",
    min_value=0.0,
    value=20.0
)

AveRooms = st.number_input(
    "Average Rooms",
    min_value=0.0,
    value=5.0
)

AveBedrms = st.number_input(
    "Average Bedrooms",
    min_value=0.0,
    value=1.0
)

Population = st.number_input(
    "Population",
    min_value=0.0,
    value=1000.0
)

AveOccup = st.number_input(
    "Average Occupancy",
    min_value=0.0,
    value=3.0
)

Latitude = st.number_input(
    "Latitude",
    min_value=32.0,
    max_value=42.0,
    value=34.0
)

Longitude = st.number_input(
    "Longitude",
    min_value=-125.0,
    max_value=-114.0,
    value=-118.0
)


if st.button("Predict House Price"):

    input_data = pd.DataFrame([{
        "MedInc": MedInc,
        "HouseAge": HouseAge,
        "AveRooms": AveRooms,
        "AveBedrms": AveBedrms,
        "Population": Population,
        "AveOccup": AveOccup,
        "Latitude": Latitude,
        "Longitude": Longitude
    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated House Value: "
        f"${prediction * 100000:,.2f}"
    )

    st.info(
        "This is an estimated value, "
        "not a guaranteed market price."
    )
