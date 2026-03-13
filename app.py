import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load Data
def loadData():
    with open('df.pkl', 'rb') as file:
        data = pickle.load(file)
    return data

# Load Model
def loadModel():
    with open('pipeline.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

df = loadData()
model = loadModel()

# Sidebar
st.sidebar.header('Navigation')
page = st.sidebar.selectbox('Select Page', ['Predictions', 'Analytics Dashboard'])


# ---------------- PREDICTION PAGE ---------------- #

if page == "Predictions":

    st.title("🏠 Property Price Prediction")

    st.header("Property Features")

    property_type = st.selectbox("Property Type", df['property_type'].unique())
    sector = st.selectbox("Sector", df['sector'].unique())
    bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=2)
    bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
    balcony = st.number_input("Number of Balconies", min_value=0, max_value=5, value=1)
    agePossession = st.selectbox("Age of Possession", df['agePossession'].unique())
    area = st.number_input("Area in Sq. Ft.", min_value=500, max_value=10000, value=1000)
    servant_room = st.selectbox("Servant Room", df['servant room'].unique())
    store_room = st.selectbox("Store Room", df['store room'].unique())
    furnishing_type = st.selectbox("Furnishing Type", df['furnish'].unique())
    luxury_category = st.selectbox("Luxury Category", df['features'].unique())
    floor_category = st.selectbox("Floor Category", df['floor'].unique())

    button = st.button('Predict Price')

    if button:

        user_input = pd.DataFrame({
            'property_type': [property_type],
            'sector': [sector],
            'bedRoom': [bedrooms],
            'bathroom': [bathrooms],
            'balcony': [balcony],
            'agePossession': [agePossession],
            'area': [area],
            'servant room': [servant_room],
            'store room': [store_room],
            'furnish': [furnishing_type],
            'features': [luxury_category],
            'floor': [floor_category]
        })

        predicted_price = model.predict(user_input)

        st.success(f"💰 Estimated Price: ₹{predicted_price[0]:.2f} Cr")


# ---------------- ANALYTICS DASHBOARD PAGE ---------------- #

elif page == "Analytics Dashboard":

    st.title("📊 Real Estate Analytics Dashboard")

    st.write("This dashboard provides insights into Gurgaon real estate data such as price trends, sector-wise distribution, and property features.")

    st.subheader("Dashboard Overview")

    # Add your dashboard image here
    st.image("dashboard.png", caption="Real Estate Analytics Dashboard", use_container_width=True)

    st.write("""
    The analytics dashboard highlights:
    - Sector-wise property price trends
    - Distribution of property types
    - Average price by number of bedrooms
    - Area vs price relationship
    """)