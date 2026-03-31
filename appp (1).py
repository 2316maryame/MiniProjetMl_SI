import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. تmodel = joblib.load('house_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')


st.set_page_config(page_title="USA House Price Predictor", layout="centered")

st.title("🏠 Prédiction des Prix des Maisons (USA)")
st.write("Entrez les caractéristiques de la maison pour obtenir une estimation du prix.")

st.divider()


col1, col2 = st.columns(2)

with col1:
    bedrooms = st.number_input("Nombre de chambres (Bedrooms)", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Nombre de salles de bain", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
    sqft_living = st.number_input("Surface habitable (sqft_living)", min_value=300, value=2000)
    floors = st.selectbox("Nombre d'étages", [1, 2, 3])

with col2:
    city = st.selectbox("Ville (City)", le.classes_)
    yr_built = st.number_input("Année de construction", min_value=1900, max_value=2024, value=2000)
    condition = st.slider("Condition de la maison (1-5)", 1, 5, 3)
    view = st.slider("Qualité de la vue (0-4)", 0, 4, 0)


if st.button("Estimer le Prix 💰"):
    
    
    #LabelEncoder
    city_encoded = le.transform([city])[0]
    
    
    year = 2024
    month = 3
    
    
    input_data = pd.DataFrame([[
        bedrooms, bathrooms, sqft_living, 5000, floors, 0, view, condition, 
        sqft_living, 0, yr_built, 0, city_encoded, year, month
    ]], columns=model.feature_names_in_) 

    # Scaling
    input_scaled = scaler.transform(input_data)
    
    # Prediction
    prediction = model.predict(input_scaled)
    
    #
    st.success(f"### Le prix estimé est de : ${prediction[0]:,.2f}")
    st.balloons()

st.sidebar.info("Projet Système Intelligent - Mini Projet ML")