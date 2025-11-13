import pandas as pd
import joblib
from datetime import datetime

# ======================================================
# 1️⃣ Chargement du modèle entraîné
# ======================================================
model_path = "../models/match_predictor.pkl"
model = joblib.load(model_path)
print(f"✅ Modèle chargé depuis {model_path}")

# ======================================================
# 2️⃣ Chargement des matchs à prédire
# ======================================================
# Exemple : fichier CSV avec les matchs à venir
upcoming_path = "../data/upcoming_matches.csv"
upcoming = pd.read_csv(upcoming_path)

print(f"📅 {len(upcoming)} matchs à prédire :")
print(upcoming[["home_team", "away_team"]].head())

# ======================================================
# 3️⃣ Sélection et préparation des features
# ======================================================
X_upcoming = upcoming[[
    'home_form', 'away_form',
    'attack_strength', 'defense_strength',
    'attack_strength_away', 'defense_strength_away'
]]

# ======================================================
# 4️⃣ Prédictions
# ======================================================
predictions = model.predict(X_upcoming)
upcoming["predicted_result"] = predictions

# ======================================================
# 5️⃣ Ajout de la date et de l’heure de prédiction
# ======================================================
upcoming["prediction_date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ======================================================
# 6️⃣ Sauvegarde des prédictions
# ======================================================
output_path = "../data/predictions.csv"
upcoming.to_csv(output_path, index=False)
print(f"💾 Prédictions sauvegardées dans {output_path}")

# ======================================================
# 7️⃣ Aperçu des résultats
# ======================================================
print("\n=== 🧩 Résultats des prédictions ===")
print(upcoming[["date", "home_team", "away_team", "predicted_result"]].head())
