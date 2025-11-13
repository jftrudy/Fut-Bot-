# scripts/fetch_upcoming_matches.py

import requests
import pandas as pd
from datetime import datetime

API_TOKEN = "TON_API_KEY_ICI"  # ⚠️ Remplace par ta clé Football-Data.org
BASE_URL = "https://api.football-data.org/v4/competitions/PL/matches?status=SCHEDULED"

def fetch_upcoming_matches():
    headers = {"X-Auth-Token": API_TOKEN}
    response = requests.get(BASE_URL, headers=headers)
    
    if response.status_code != 200:
        print(f"❌ Erreur {response.status_code} : {response.text}")
        return None
    
    data = response.json()
    matches = data.get("matches", [])
    
    if not matches:
        print("⚠️ Aucun match à venir trouvé.")
        return None

    # Transformation en DataFrame
    df = pd.DataFrame([
        {
            "date": datetime.fromisoformat(m["utcDate"].replace("Z", "")),
            "home_team": m["homeTeam"]["name"],
            "away_team": m["awayTeam"]["name"]
        }
        for m in matches
    ])

    # Tri par date
    df.sort_values(by="date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Sauvegarde
    df.to_csv("data/upcoming_matches.csv", index=False)
    print(f"✅ {len(df)} matchs à venir enregistrés dans data/upcoming_matches.csv")

    return df


if __name__ == "__main__":
    fetch_upcoming_matches()
