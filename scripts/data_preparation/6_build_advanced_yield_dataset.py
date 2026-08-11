import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

YIELD_CSV = BASE / "data/yield/crop_yield_prediction.csv"
SOIL_CSV = BASE / "data/yield/maharashtra_soil_reference.csv"
OUT_CSV = BASE / "data/yield/yield_training_data.csv"

yield_df = pd.read_csv(YIELD_CSV)
soil_df = pd.read_csv(SOIL_CSV)

# ---------------------------
# SANITY CHECK
# ---------------------------
if "Region" not in yield_df.columns:
    raise ValueError("Yield CSV must contain a 'Region' column")

# ---------------------------
# MERGE (REGION → SOIL)
# ---------------------------
merged = pd.merge(
    yield_df,
    soil_df,
    on="Region",
    how="left"
)

if merged.isna().any().any():
    print("⚠️ Warning: Some rows missing soil reference data")

merged.to_csv(OUT_CSV, index=False)

print("✅ Final yield training dataset created")
print("Shape:", merged.shape)
