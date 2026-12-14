import json
import boto3
import streamlit as st

runtime_client = boto3.client("sagemaker-runtime")
ENDPOINT_NAME = "wine-quality-endpoint-v28"

st.title("Wine Quality Predictor")

fixed_acidity = st.number_input("Fixed Acidity", value=7.4)
volatile_acidity = st.number_input("Volatile Acidity", value=0.70)
citric_acid = st.number_input("Citric Acid", value=0.00)
residual_sugar = st.number_input("Residual Sugar", value=1.9)
chlorides = st.number_input("Chlorides", value=0.076)
free_sulfur = st.number_input("Free Sulfur Dioxide", value=11.0)
total_sulfur = st.number_input("Total Sulfur Dioxide", value=34.0)
density = st.number_input("Density", value=0.9978, format="%.4f")
pH = st.number_input("pH", value=3.51)
sulphates = st.number_input("Sulphates", value=0.56)
alcohol = st.number_input("Alcohol", value=9.4)

if st.button("Predict"):
    features = [[
        fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
        chlorides, free_sulfur, total_sulfur, density, pH, sulphates, alcohol
    ]]
    
    try:
        response = runtime_client.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps(features)
        )
        prediction = json.loads(response["Body"].read().decode())
        st.write(f"Predicted Quality Score: {prediction[0]}")
    except Exception as e:
        st.error(f"Error: {e}")

