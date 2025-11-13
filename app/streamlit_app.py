import streamlit as st
import pandas as pd
import joblib
import os

# ======================================================
# 1️⃣ Chargement du modèle
# ======================================================
MODEL_PATH = "../model/models/match_predictor.pkl"

st.title("⚽ Prédiction de matchs - Premier League")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Modèle introuvable ! Lance d'abord `train_model.py` pour créer le modèle.")
    st.stop()

model = joblib.load(MODEL_PATH)
st.success("✅ Modèle chargé avec succès !")

# ======================================================
# 2️⃣ Chargement des matchs à venir
# ======================================================
DATA_PATH = "../data/predictions/upcoming_predictions.csv"

if not os.path.exists(DATA_PATH):
    st.warning("⚠️ Aucune donnée de match à venir trouvée. Lance `predict_upcoming.py` d'abord.")
    st.stop()

df = pd.read_csv(DATA_PATH)
st.subheader("📅 Matchs à venir")
st.dataframe(df[["date", "home_team", "away_team", "interpretation"]])

# ======================================================
# 3️⃣ Sélection d’un match pour affichage détaillé
# ======================================================
st.subheader("🔍 Détails du match")

selected_match = st.selectbox(
    "Choisis un match :",
    df["home_team"] + " vs " + df["away_team"]
)

match = df.iloc[selected_match.index(selected_match)] if hasattr(selected_match, "index") else \
    df.loc[df["home_team"] + " vs " + df["away_team"] == selected_match].iloc[0]

col1, col2 = st.columns(2)
with col1:
    st.metric("🏠 Équipe à domicile", match["home_team"])
    st.metric("Taux de victoire domicile", f"{match['home_win_rate']*100:.1f}%")
    st.metric("Buts marqués (moy.)", f"{match['home_avg_goals_scored']:.2f}")
    st.metric("Buts encaissés (moy.)", f"{match['home_avg_goals_conceded']:.2f}")

with col2:
    st.metric("✈️ Équipe à l’extérieur", match["away_team"])
    st.metric("Taux de victoire extérieur", f"{match['away_win_rate']*100:.1f}%")
    st.metric("Buts marqués (moy.)", f"{match['away_avg_goals_scored']:.2f}")
    st.metric("Buts encaissés (moy.)", f"{match['away_avg_goals_conceded']:.2f}")

# ======================================================
# 4️⃣ Résultat prédit
# ======================================================
st.subheader("📊 Prédiction du modèle")
st.info(match["interpretation"])

# ======================================================
# 5️⃣ Footer
# ======================================================
st.markdown("---")
st.caption("Projet de prédiction de matchs de football - Machine Learning ⚽")

