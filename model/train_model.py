# ======================================================
# 🧠 Script : train_model.py
# Objectif : Entraîner un modèle robuste de prédiction de résultats de match
# ======================================================

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# ======================================================
# 1️⃣ Chargement des données préparées
# ======================================================
data_path = "../data/matches_prepared.csv"

if not os.path.exists(data_path):
    raise FileNotFoundError("❌ Le fichier matches_prepared.csv est introuvable. Lance d'abord feature_engineering.py !")

df = pd.read_csv(data_path)
print(f"✅ Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")

# ======================================================
# 2️⃣ Création de nouvelles features pour enrichir les données
# ======================================================
df["goal_diff"] = df["home_avg_goals_scored"] - df["away_avg_goals_scored"]
df["defense_diff"] = df["away_avg_goals_conceded"] - df["home_avg_goals_conceded"]
df["combined_win_rate"] = df["home_win_rate"] - df["away_win_rate"]

# ======================================================
# 3️⃣ Sélection des features d'entraînement
# ======================================================
features = [
    "home_win_rate", "away_win_rate",
    "home_avg_goals_scored", "away_avg_goals_scored",
    "home_avg_goals_conceded", "away_avg_goals_conceded",
    "goal_diff", "defense_diff", "combined_win_rate"
]
target = "result"

X = df[features]
y = df[target]

# ======================================================
# 4️⃣ Séparation des données en train/test
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=True, random_state=42
)

print(f"📊 Jeu d'entraînement : {X_train.shape}, Jeu de test : {X_test.shape}")

# ======================================================
# 5️⃣ Pipeline : StandardScaler + RandomForest équilibré
# ======================================================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced_subsample",
        random_state=42
    ))
])

# ======================================================
# 6️⃣ Recherche d'hyperparamètres (GridSearchCV)
# ======================================================
param_grid = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [10, 12, 14],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4]
}

print("🔍 Optimisation des hyperparamètres (GridSearch)...")
grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=2)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("✅ Best params:", grid.best_params_)

# ======================================================
# 7️⃣ Évaluation du modèle sur le jeu de test
# ======================================================
y_pred = best_model.predict(X_test)

print("\n=== Rapport de classification (test) ===")
print(classification_report(y_test, y_pred))

print("=== Matrice de confusion ===")
print(confusion_matrix(y_test, y_pred))

# ======================================================
# 8️⃣ Sauvegarde du modèle
# ======================================================
os.makedirs("../model/models", exist_ok=True)
model_path = "../model/models/match_predictor.pkl"
joblib.dump(best_model, model_path)
print(f"\n✅ Modèle sauvegardé dans : {model_path}")
