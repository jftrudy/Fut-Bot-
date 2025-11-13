import os
import requests
import pandas as pd
from dotenv import load_dotenv

# Charger la clé API
load_dotenv()
API_KEY = os.getenv("API_KEY")

# Vérification
if not API_KEY:
    raise ValueError("⚠️ Clé API manquante ! Assure-toi d'avoir un fichier .env avec API_KEY=ta_cle")

# 📡 Base URL de l'API Football-Data.org
BASE_URL = "https://api.football-data.org/v4"

# Headers pour l'authentification
HEADERS = {"X-Auth-Token": API_KEY}

# 📁 Dossier de sortie
os.makedirs("data", exist_ok=True)

# -------------------------------
# 1️⃣ Récupération des matchs passés
# -------------------------------
def fetch_past_matches(competition="PL", season=2024):
    print("📥 Récupération des matchs passés...")
    url = f"{BASE_URL}/competitions/{competition}/matches?season={season}"
    response = requests.get(url, headers=HEADERS)

    if response.status_code != 200:
        raise Exception(f"Erreur API (matchs passés) : {response.status_code} - {response.text}")

    data = response.json()
    matches = data.get("matches", [])

    matches_data = []
    for match in matches:
        if match["status"] != "FINISHED":
            continue  # On ne garde que les matchs terminés

        home = match["homeTeam"]["name"]
        away = match["awayTeam"]["name"]
        score_home = match["score"]["fullTime"]["home"]
        score_away = match["score"]["fullTime"]["away"]

        if score_home is None or score_away is None:
            continue

        # Déterminer le résultat
        if score_home > score_away:
            result = "HomeWin"
        elif score_home < score_away:
            result = "AwayWin"
        else:
            result = "Draw"

        matches_data.append({
            "date": match["utcDate"],
            "home_team": home,
            "away_team": away,
            "home_goals": score_home,
            "away_goals": score_away,
            "result": result
        })

    df_past = pd.DataFrame(matches_data)
    df_past.to_csv("../data/matches.csv", index=False)
    print(f"✅ {len(df_past)} matchs historiques enregistrés dans data/matches.csv")

# -------------------------------
# 2️⃣ Récupération des matchs à venir
# -------------------------------
def fetch_upcoming_matches(competition="PL"):
    print("📅 Récupération des matchs à venir...")
    url = f"{BASE_URL}/competitions/{competition}/matches?status=SCHEDULED"
    response = requests.get(url, headers=HEADERS)

    if response.status_code != 200:
        raise Exception(f"Erreur API (matchs à venir) : {response.status_code} - {response.text}")

    data = response.json()
    matches = data.get("matches", [])

    matches_data = []
    for match in matches:
        matches_data.append({
            "date": match["utcDate"],
            "home_team": match["homeTeam"]["name"],
            "away_team": match["awayTeam"]["name"]
        })

    df_upcoming = pd.DataFrame(matches_data)
    df_upcoming.to_csv("data/upcoming_matches_raw.csv", index=False)
    print(f"✅ {len(df_upcoming)} matchs à venir enregistrés dans data/upcoming_matches_raw.csv")

# -------------------------------
# 3️⃣ Exécution principale
# -------------------------------
if __name__ == "__main__":
    fetch_past_matches(season=2024)
    fetch_upcoming_matches()
    print("🎯 Données téléchargées avec succès !")
