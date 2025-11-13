# ===============================
# ⚽ predict_today.py — Prédictions des matchs du jour
# ===============================
import requests
import pandas as pd
import joblib
import os
from datetime import datetime

# === Chemins ===
MODEL_FILE = "models/match_predictor.pkl"
API_URL = "https://api.football-data.org/v4/competitions/PL/matches"
API_KEY = "VOTRE_API_KEY_ICI"  # ⚠️ Mets ton API key ici

# === Vérification du modèle ===
if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError("⚠️ Le modèle n'existe pas. Exécute d'abord train_model.py")

# === Chargement du modèle ===
model = joblib.load(MODEL_FILE)
print("✅ Modèle chargé avec succès.")

# === Récupération des matchs du jour via l’API ===
today = datetime.now().strftime("%Y-%m-%d")
headers = {"X-Auth-Token": API_KEY}
params = {"dateFrom": today, "dateTo": today}

response = requests.get(API_URL, headers=headers, params=params)
data = response.json()

matches = data.get("matches", [])

if not matches:
    print(f"⚠️ Aucun match prévu aujourd’hui ({today}).")
    exit()

print(f"📅 {len(matches)} matchs trouvés pour le {today}")

# === Transformation des données en DataFrame ===
df_today = pd.DataFrame([{
    "date": m["utcDate"],
    "home_team": m["homeTeam"]["name"],
    "away_team": m["awayTeam"]["name"]
} for m in matches])

# === Ajout de features basiques simulées (sera remplacé par des vraies stats) ===
# En attendant d’avoir un vrai historique pour chaque équipe
df_today["home_form"] = 0.5
df_today["away_form"] = 0.5
df_today["home_goals"] = 1.0
df_today["away_goals"] = 1.0
df_today["goal_diff"] = df_today["home_goals"] - df_today["away_goals"]

# === Sélection des variables explicatives ===
X_today = df_today[["home_form", "away_form", "home_goals", "away_goals", "goal_diff"]]

# === Prédictions ===
predictions = model.predict(X_today)
df_today["predicted_result"] = predictions

# === Résultats ===
print("\n🔮 PRÉDICTIONS DES MATCHS DU JOUR")
print(df_today[["home_team", "away_team", "predicted_result"]])

# === (Optionnel) Sauvegarde ===
os.makedirs("data/predictions", exist_ok=True)
output_file = f"data/predictions/predictions_{today}.csv"
df_today.to_csv(output_file, index=False)
print(f"\n✅ Résultats sauvegardés dans {output_file}")
