import streamlit as st
import httpx
import pandas as pd
import numpy as np
import json
import time

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 California House Price Predictor")
st.markdown("Enter housing features below to predict the median house value.")

with st.sidebar:
    st.header("⚙️ Connection")
    api_url = st.text_input("API URL", value=API_URL)

    if st.button("Check API Health"):
        try:
            resp = httpx.get(f"{api_url}/", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                st.success(f"Status: {data['status']}")
                st.info(f"Model: {data['model_name']} | Loaded: {data['model_loaded']}")
            else:
                st.error(f"API returned {resp.status_code}")
        except Exception as e:
            st.error(f"Connection failed: {e}")

    st.header("📊 Model Info")
    if st.button("Load Model Info"):
        try:
            resp = httpx.get(f"{api_url}/info", timeout=5)
            if resp.status_code == 200:
                st.json(resp.json())
            else:
                st.error("Model not loaded yet")
        except Exception as e:
            st.error(f"Error: {e}")

tab1, tab2, tab3 = st.tabs(["Single Prediction", "Batch Prediction", "Feature Analysis"])

with tab1:
    st.header("Single House Prediction")

    col1, col2 = st.columns(2)

    with col1:
        med_inc = st.number_input("Median Income ($10Ks)", min_value=0.0, max_value=20.0, value=3.5, step=0.1)
        house_age = st.number_input("House Age (years)", min_value=0, max_value=100, value=25, step=1)
        ave_rooms = st.number_input("Avg Rooms per Household", min_value=1.0, max_value=50.0, value=5.5, step=0.1)
        ave_bedrms = st.number_input("Avg Bedrooms per Household", min_value=0.5, max_value=10.0, value=1.1, step=0.1)

    with col2:
        population = st.number_input("Block Population", min_value=1, max_value=50000, value=1500, step=10)
        ave_occup = st.number_input("Avg Household Occupancy", min_value=1.0, max_value=10.0, value=3.0, step=0.1)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=34.5, step=0.01)
        longitude = st.number_input("Longitude", min_value=-124.0, max_value=-114.0, value=-118.5, step=0.01)

    payload = {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude,
    }

    if st.button("Predict Price", type="primary", use_container_width=True):
        with st.spinner("Predicting..."):
            try:
                start = time.time()
                resp = httpx.post(f"{API_URL}/predict", json=payload, timeout=10)
                elapsed = (time.time() - start) * 1000
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(f"Predicted Price: **${result['prediction'] * 100000:,.0f}**")
                    st.caption(f"Model: {result['model_name']} | Response time: {elapsed:.0f}ms")
                else:
                    st.error(f"Error: {resp.text}")
            except Exception as e:
                st.error(f"Request failed: {e}")

with tab2:
    st.header("Batch Prediction (CSV Upload)")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.dataframe(df.head())
        if st.button("Run Batch Prediction", type="primary"):
            required = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
            missing = [c for c in required if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                instances = df[required].to_dict(orient="records")
                with st.spinner(f"Predicting {len(instances)} rows..."):
                    try:
                        resp = httpx.post(
                            f"{API_URL}/predict/batch",
                            json={"instances": instances},
                            timeout=30,
                        )
                        if resp.status_code == 200:
                            result = resp.json()
                            df["PredictedPrice_$"] = [f"${p * 100000:,.0f}" for p in result["predictions"]]
                            st.dataframe(df)
                            csv = df.to_csv(index=False)
                            st.download_button("Download Results", csv, "predictions.csv", "text/csv")
                        else:
                            st.error(f"Error: {resp.text}")
                    except Exception as e:
                        st.error(f"Request failed: {e}")

with tab3:
    st.header("Feature Analysis")
    st.markdown("""
    ### Feature Descriptions

    | Feature | Description | Typical Range |
    |---------|-------------|---------------|
    | **MedInc** | Median household income (in $10K) | $2K - $150K |
    | **HouseAge** | Median house age (years) | 1 - 52 |
    | **AveRooms** | Average rooms per household | 2 - 15 |
    | **AveBedrms** | Average bedrooms per household | 0.5 - 5 |
    | **Population** | Block group population | 1 - 35,000 |
    | **AveOccup** | Average household occupancy | 1 - 10 |
    | **Latitude** | Latitude coordinate | 32 - 42 |
    | **Longitude** | Longitude coordinate | -124 to -114 |

    ### Feature Correlation

    Higher **MedInc** and **AveRooms** tend to increase house prices.
    Higher **Latitude** (northward) and **AveOccup** tend to decrease prices.
    """)
