import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data/yield/yield_training_data.csv"
MODEL = BASE / "models/yield_model.pkl"

df = pd.read_csv(DATA)

X = df.drop(columns=["yield"])
y = df["yield"]

num_cols = ["Avg_N", "Avg_P", "Avg_K", "Avg_pH"]
cat_cols = ["Crop", "State", "Soil_Type"]

preprocess = ColumnTransformer([
    ("num", "passthrough", num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

model = RandomForestRegressor(
    n_estimators=400,
    max_depth=16,
    random_state=42,
    n_jobs=-1
)

pipe = Pipeline([
    ("prep", preprocess),
    ("model", model)
])

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)

print("R²:", round(r2_score(yte, pred), 4))
print("MAE:", round(mean_absolute_error(yte, pred), 2))

joblib.dump(pipe, MODEL)
print("✅ Yield model saved")
