import pandas as pd
import numpy as np
import requests
import joblib
import os
from sklearn.preprocessing import StandardScaler

# ======================================================
# 1️⃣ Chargement du modèle
# ======================================================
model_path = "../model/models/match_predictor.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError("❌ Lance d'abord train_model.py pour créer le modèle !")

model = joblib.load(model_path)
print("✅ Modèle chargé avec succès !")

# ======================================================
# 2️⃣ Récupération des matchs à venir via l'API
# ======================================================
API_URL = "https://api.football-data.org/v4/competitions/PL/matches"
API_KEY = "1284d49ff2614ae989118ad81dcd909e"  # ⚠️ Remplace par ta clé valide

headers = {"X-Auth-Token": API_KEY}
response = requests.get(API_URL, headers=headers)

if response.status_code != 200:
    raise Exception(f"❌ Erreur API ({response.status_code}) : {response.text}")

matches = response.json()["matches"]
upcoming_matches = [m for m in matches if m["status"] == "SCHEDULED"]

print(f"\n📅 {len(upcoming_matches)} matchs à venir récupérés depuis l'API !")

# ======================================================
# 3️⃣ Construction du DataFrame des matchs à venir
# ======================================================
data = []
for match in upcoming_matches:
    home = match["homeTeam"]["name"]
    away = match["awayTeam"]["name"]
    date = match["utcDate"]

    # ⚠️ Données simulées — à remplacer plus tard par de vraies stats
    home_win_rate = np.random.uniform(0.4, 0.9)
    away_win_rate = np.random.uniform(0.4, 0.9)
    home_avg_goals_scored = np.random.uniform(0.8, 2.5)
    away_avg_goals_scored = np.random.uniform(0.8, 2.5)
    home_avg_goals_conceded = np.random.uniform(0.5, 2.0)
    away_avg_goals_conceded = np.random.uniform(0.5, 2.0)

    # 🔹 Calcul de features dérivées
    goal_diff = home_avg_goals_scored - away_avg_goals_scored
    defense_diff = away_avg_goals_conceded - home_avg_goals_conceded
    combined_win_rate = (home_win_rate - away_win_rate)

    data.append({
        "date": date,
        "home_team": home,
        "away_team": away,
        "home_win_rate": home_win_rate,
        "away_win_rate": away_win_rate,
        "home_avg_goals_scored": home_avg_goals_scored,
        "away_avg_goals_scored": away_avg_goals_scored,
        "home_avg_goals_conceded": home_avg_goals_conceded,
        "away_avg_goals_conceded": away_avg_goals_conceded,
        "goal_diff": goal_diff,
        "defense_diff": defense_diff,
        "combined_win_rate": combined_win_rate
    })

df_upcoming = pd.DataFrame(data)
print(f"✅ Données préparées : {df_upcoming.shape[0]} matchs analysés\n")

# ======================================================
# 4️⃣ Vérification avant la prédiction
# ======================================================
if hasattr(model, "feature_names_in_"):
    features = model.feature_names_in_.tolist()
    print("✅ Features attendues par le modèle :", features)
else:
    features = [
        "home_win_rate", "away_win_rate",
        "home_avg_goals_scored", "away_avg_goals_scored",
        "home_avg_goals_conceded", "away_avg_goals_conceded",
        "goal_diff", "defense_diff", "combined_win_rate"
    ]
    print("⚠️ Le modèle ne contient pas de metadata, utilisation des features par défaut.")

# Vérification des colonnes manquantes
missing_features = [f for f in features if f not in df_upcoming.columns]
if missing_features:
    raise ValueError(f"❌ Colonnes manquantes dans les données à prédire : {missing_features}")

# Remplacer les NaN (sécurité)
df_upcoming = df_upcoming.fillna(df_upcoming.mean(numeric_only=True))

print("📊 Vérification des NaN terminée.")
print(df_upcoming[features].head())

# ======================================================
# 5️⃣ Prédiction
# ======================================================
print("\n🔮 Prédiction en cours...")
predictions = model.predict(df_upcoming[features])
df_upcoming["prediction"] = predictions

# ======================================================
# 6️⃣ Interprétation des résultats
# ======================================================
def interpret(row):
    if row["prediction"] == "HomeWin":
        return f"🏠 {row['home_team']} gagne"
    elif row["prediction"] == "AwayWin":
        return f"✈️ {row['away_team']} gagne"
    else:
        return "🤝 Match nul"

df_upcoming["interpretation"] = df_upcoming.apply(interpret, axis=1)

# ======================================================
# 7️⃣ Sauvegarde et affichage
# ======================================================
os.makedirs("../data/predictions", exist_ok=True)
output_path = "../data/predictions/upcoming_predictions.csv"
df_upcoming.to_csv(output_path, index=False)

print(f"\n✅ Prédictions sauvegardées dans : {output_path}")
print(df_upcoming[["date", "home_team", "away_team", "interpretation"]].head(10))
