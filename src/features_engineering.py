import pandas as pd
import numpy as np
import os

# 📁 Chargement des données
past_matches_path = "../data/matches.csv"
upcoming_matches_path = "../data/upcoming_matches_raw.csv"

if not os.path.exists(past_matches_path):
    raise FileNotFoundError("❌ Fichier data/matches.csv introuvable. Lance d'abord fetch_data.py !")

# Charger les matchs passés
df = pd.read_csv(past_matches_path)
df["date"] = pd.to_datetime(df["date"])

# -------------------------------
# 1️⃣ Construction de statistiques par équipe
# -------------------------------

# Calculer pour chaque équipe ses buts marqués, encaissés, victoires, etc.
def build_team_stats(df):
    team_stats = []

    teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
    for team in teams:
        home_matches = df[df["home_team"] == team]
        away_matches = df[df["away_team"] == team]

        total_played = len(home_matches) + len(away_matches)
        if total_played == 0:
            continue

        goals_scored = home_matches["home_goals"].sum() + away_matches["away_goals"].sum()
        goals_conceded = home_matches["away_goals"].sum() + away_matches["home_goals"].sum()

        wins = (
            (home_matches["home_goals"] > home_matches["away_goals"]).sum()
            + (away_matches["away_goals"] > away_matches["home_goals"]).sum()
        )
        draws = (
            (home_matches["home_goals"] == home_matches["away_goals"]).sum()
            + (away_matches["away_goals"] == away_matches["home_goals"]).sum()
        )
        losses = total_played - wins - draws

        win_rate = wins / total_played if total_played > 0 else 0
        avg_goals_scored = goals_scored / total_played
        avg_goals_conceded = goals_conceded / total_played

        team_stats.append({
            "team": team,
            "matches_played": total_played,
            "win_rate": win_rate,
            "avg_goals_scored": avg_goals_scored,
            "avg_goals_conceded": avg_goals_conceded,
        })

    return pd.DataFrame(team_stats)

# Générer les stats
team_stats = build_team_stats(df)

# -------------------------------
# 2️⃣ Fusion des stats dans le dataset principal
# -------------------------------

df = df.merge(team_stats, left_on="home_team", right_on="team", how="left")
df = df.rename(columns={
    "win_rate": "home_win_rate",
    "avg_goals_scored": "home_avg_goals_scored",
    "avg_goals_conceded": "home_avg_goals_conceded",
})
df = df.drop(columns=["team", "matches_played"])

df = df.merge(team_stats, left_on="away_team", right_on="team", how="left")
df = df.rename(columns={
    "win_rate": "away_win_rate",
    "avg_goals_scored": "away_avg_goals_scored",
    "avg_goals_conceded": "away_avg_goals_conceded",
})
df = df.drop(columns=["team", "matches_played"])

# -------------------------------
# 3️⃣ Sauvegarde du dataset enrichi
# -------------------------------

os.makedirs("data", exist_ok=True)
df.to_csv("../data/matches_prepared.csv", index=False)
print(f"✅ Dataset enrichi enregistré : data/matches_prepared.csv ({len(df)} lignes)")

# -------------------------------
# 4️⃣ Enrichissement des matchs à venir
# -------------------------------

if os.path.exists(upcoming_matches_path):
    df_upcoming = pd.read_csv(upcoming_matches_path)
    df_upcoming["date"] = pd.to_datetime(df_upcoming["date"])

    df_upcoming = df_upcoming.merge(team_stats, left_on="home_team", right_on="team", how="left")
    df_upcoming = df_upcoming.rename(columns={
        "win_rate": "home_win_rate",
        "avg_goals_scored": "home_avg_goals_scored",
        "avg_goals_conceded": "home_avg_goals_conceded",
    })
    df_upcoming = df_upcoming.drop(columns=["team", "matches_played"])

    df_upcoming = df_upcoming.merge(team_stats, left_on="away_team", right_on="team", how="left")
    df_upcoming = df_upcoming.rename(columns={
        "win_rate": "away_win_rate",
        "avg_goals_scored": "away_avg_goals_scored",
        "avg_goals_conceded": "away_avg_goals_conceded",
    })
    df_upcoming = df_upcoming.drop(columns=["team", "matches_played"])

    df_upcoming.to_csv("../data/upcoming_matches.csv", index=False)
    print(f"✅ Matchs à venir enrichis enregistrés : data/upcoming_matches.csv ({len(df_upcoming)} lignes)")
