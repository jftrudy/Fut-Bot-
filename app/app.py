import streamlit as st # type: ignore
import pandas as pd
import joblib

# Charger le modèle
model = joblib.load("model/model/football_predictor_model.pkl")

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="centered")

st.title("⚽ Prédicteur de Matchs - Premier League")

st.write("Entrez les statistiques des équipes pour prédire le résultat du match :")

home_strength = st.slider("Force de l’équipe à domicile", 50, 100, 75)
away_strength = st.slider("Force de l’équipe à l’extérieur", 50, 100, 70)
home_form = st.slider("Forme récente (domicile)", 0.0, 1.0, 0.6)
away_form = st.slider("Forme récente (extérieur)", 0.0, 1.0, 0.5)

if st.button("🔮 Prédire le résultat"):
    data = pd.DataFrame({
        "home_strength": [home_strength],
        "away_strength": [away_strength],
        "home_form": [home_form],
        "away_form": [away_form]
    })
    
    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0]
    
    st.subheader("Résultat prédit :")
    st.success(pred)
    
    st.write("### Probabilités :")
    st.write(f"🏠 Victoire domicile : {proba[0]:.2f}")
    st.write(f"🤝 Match nul : {proba[1]:.2f}")
    st.write(f"🚗 Victoire extérieur : {proba[2]:.2f}")
