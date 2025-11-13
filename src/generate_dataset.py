"""
generate_dataset.py
--------------------
Ce script génère un dataset simulé de matchs de Premier League.
Chaque ligne représente un match avec diverses statistiques d'avant-match,
et un résultat (victoire/défaite/draw).

Le dataset sera sauvegardé dans le dossier ../data/matches.csv
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random

# =========================================
# 1️⃣ Création du dossier data s'il n'existe pas
# =========================================
os.makedirs("../data", exist_ok=True)

# =========================================
# 2️⃣ Paramètres de base
# =========================================
teams = [
    "Arsenal", "Manchester City", "Liverpool", "Chelsea", "Tottenham",
    "Manchester United", "Newcastle", "Brighton", "Aston Villa", "West Ham",
    "Brentford", "Crystal Palace", "Fulham", "Everton", "Nottingham Forest",
    "Wolves", "Bournemouth", "Sheffield United", "Burnley", "Luton Town"
]

n_matches = 1000  # nombre de matchs simulés
start_date = datetime(2022, 8, 1)

# =========================================
# 3️⃣ Génération des matchs
# =========================================
data = []

for i in range(n_matches):
    # Sélection aléatoire des équipes (différentes)
    home_team, away_team = np.random.choice(teams, size=2, replace=False)

    # Statistiques simulées
    home_strength = np.random.uniform(60, 100)
    away_strength = np.random.uniform(60, 100)
    home_form = np.random.uniform(0.4, 1.0)
    away_form = np.random.uniform(0.4, 1.0)
    home_advantage = np.random.uniform(0.9, 1.1)

    # Score simulé
    home_goals = int(np.random.poisson(home_strength / 30 * home_form * home_advantage))
    away_goals = int(np.random.poisson(away_strength / 30 * away_form))

    # Résultat (0 = défaite domicile, 1 = match nul, 2 = victoire domicile)
    if home_goals > away_goals:
        result = "HomeWin"
    elif home_goals < away_goals:
        result = "AwayWin"
    else:
        result = "Draw"

    match_date = start_date + timedelta(days=i)

    data.append([
        match_date.date(),
        home_team, away_team,
        home_strength, away_strength,
        home_form, away_form,
        home_goals, away_goals,
        result
    ])

# =========================================
# 4️⃣ Création du DataFrame
# =========================================
columns = [
    "date", "home_team", "away_team",
    "home_strength", "away_strength",
    "home_form", "away_form",
    "home_goals", "away_goals", "result"
]

df = pd.DataFrame(data, columns=columns)

# =========================================
# 5️⃣ Sauvegarde du fichier
# =========================================
output_path = "../data/matches.csv"
df.to_csv(output_path, index=False)

print(f"✅ Dataset généré avec succès : {output_path}")
print(f"Nombre de matchs : {len(df)}")
print(df.head())
