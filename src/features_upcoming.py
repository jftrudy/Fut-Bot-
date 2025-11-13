# scripts/features_upcoming.py

import pandas as pd

def compute_team_stats(df):
    """Calcule la force et la forme des équipes à partir des matchs passés."""
    teams = set(df['home_team']).union(set(df['away_team']))
    stats = []

    for team in teams:
        # Matchs impliquant cette équipe
        team_matches = df[(df['home_team'] == team) | (df['away_team'] == team)]

        if team_matches.empty:
            continue

        # Victoires
        wins = ((team_matches['home_team'] == team) & (team_matches['result'] == 'HomeWin')).sum() + \
               ((team_matches['away_team'] == team) & (team_matches['result'] == 'AwayWin')).sum()
        
        total = len(team_matches)
        win_rate = wins / total if total > 0 else 0

        # Forme récente : derniers 5 matchs
        recent = team_matches.tail(5)
        recent_wins = ((recent['home_team'] == team) & (recent['result'] == 'HomeWin')).sum() + \
                      ((recent['away_team'] == team) & (recent['result'] == 'AwayWin')).sum()
        recent_form = recent_wins / len(recent) if len(recent) > 0 else 0

        stats.append({
            'team': team,
            'strength': round(win_rate, 3),
            'form': round(recent_form, 3)
        })

    return pd.DataFrame(stats)


def enrich_upcoming_matches():
    """Fusionne les prochains matchs avec les statistiques des équipes."""
    matches = pd.read_csv("../data/matches.csv")
    upcoming = pd.read_csv("../data/upcoming_matches.csv")

    print("🔄 Calcul des statistiques des équipes...")
    team_stats = compute_team_stats(matches)

    print("🔗 Fusion des données avec les matchs à venir...")
    enriched = upcoming.merge(team_stats, left_on='home_team', right_on='team', how='left') \
                       .rename(columns={'strength': 'home_strength', 'form': 'home_form'}) \
                       .drop(columns=['team'])

    enriched = enriched.merge(team_stats, left_on='away_team', right_on='team', how='left') \
                       .rename(columns={'strength': 'away_strength', 'form': 'away_form'}) \
                       .drop(columns=['team'])

    enriched.to_csv("../data/upcoming_matches_enriched.csv", index=False)
    print(f"✅ Données enrichies enregistrées dans data/upcoming_matches_enriched.csv")

    return enriched


if __name__ == "__main__":
    enrich_upcoming_matches()
