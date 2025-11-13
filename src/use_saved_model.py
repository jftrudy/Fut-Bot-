import joblib
import pandas as pd

model = joblib.load("model/model/football_predictor_model.pkl")

data = pd.DataFrame({
    "home_strength": [78],
    "away_strength": [70],
    "home_form": [0.6],
    "away_form": [0.5]
})

pred = model.predict(data)[0]
proba = model.predict_proba(data)[0]

print(f"Résultat prédit : {pred}")
print(f"Probabilités : {proba}")
