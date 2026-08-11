import joblib
import pandas as pd
from pathlib import Path

# ===========================
# PATHS
# ===========================
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "yield_model.pkl"
SOIL_CSV = BASE_DIR / "data" / "yield" / "soil_type_reference.csv"

# ===========================
# USER INPUT
# ===========================
Crop = "Cucumber"
State = "Maharashtra"          # contextual (trained feature)
Soil_Type = "Black"

# 🌦 Weather API output (runtime)
weather = {
    "temperature": 34.0,       # °C
    "humidity": 65.0,          # %
    "rainfall": 120.0          # mm (recent / seasonal)
}

# 🦠 Disease model output
USE_DISEASE = True
Severity = 0.45                # 0–1 (from disease model)
ALPHA = 0.5                    # disease sensitivity coefficient

# ===========================
# LOAD MODEL & SOIL DATA
# ===========================
model = joblib.load(MODEL_PATH)
soil_df = pd.read_csv(SOIL_CSV)

soil_row = soil_df[soil_df["Soil_Type"] == Soil_Type].iloc[0]

# ===========================
# BUILD MODEL INPUT (TRAINING-CONSISTENT)
# ===========================
input_data = {
    "Crop": Crop,
    "State": State,
    "Soil_Type": Soil_Type,
    "Avg_N": soil_row["Avg_N"],     # kg/ha
    "Avg_P": soil_row["Avg_P"],     # kg/ha
    "Avg_K": soil_row["Avg_K"],     # kg/ha
    "Avg_pH": soil_row["Avg_pH"]    # unitless
}

df = pd.DataFrame([input_data])

# ===========================
# STEP 1: POTENTIAL YIELD
# ===========================
Y_potential = model.predict(df)[0]   # kg/ha or ton/ha (depends on dataset)

# ===========================
# STEP 2: WEATHER ADJUSTMENT
# ===========================
def weather_factor(temp, humidity, rainfall):
    factor = 1.0

    # Temperature stress
    if temp > 35:
        factor -= 0.10
    elif temp < 15:
        factor -= 0.08

    # Humidity stress
    if humidity < 40:
        factor -= 0.07

    # Excess rainfall
    if rainfall > 150:
        factor -= 0.05

    return max(0.7, factor)   # cap damage

W_factor = weather_factor(
    weather["temperature"],
    weather["humidity"],
    weather["rainfall"]
)

# ===========================
# STEP 3: DISEASE ADJUSTMENT
# ===========================
Y_after_weather = Y_potential * W_factor

if USE_DISEASE:
    Y_final = Y_after_weather * (1 - ALPHA * Severity)
else:
    Y_final = Y_after_weather

# ===========================
# OUTPUT (WITH UNITS)
# ===========================
print("\n🌾 CROP:", Crop)
print("📍 STATE:", State)
print("🌱 SOIL TYPE:", Soil_Type)

print("\n🧪 SOIL NUTRIENTS (reference)")
print(f"  Nitrogen (N): {soil_row['Avg_N']} kg/ha")
print(f"  Phosphorus (P): {soil_row['Avg_P']} kg/ha")
print(f"  Potassium (K): {soil_row['Avg_K']} kg/ha")
print(f"  Soil pH: {soil_row['Avg_pH']}")

print("\n🌦 WEATHER CONDITIONS")
print(f"  Temperature: {weather['temperature']} °C")
print(f"  Humidity: {weather['humidity']} %")
print(f"  Rainfall: {weather['rainfall']} mm")

print("\n📈 YIELD ESTIMATION")
print(f"  Potential Yield: {Y_potential:.2f} (same unit as dataset)")
print(f"  Weather Adjustment Factor: {W_factor:.2f}")

if USE_DISEASE:
    print(f"  Disease Severity: {Severity:.2f} (0–1)")
    print(f"  Disease Sensitivity α: {ALPHA}")
    print(f"  Final Yield (weather + disease): {Y_final:.2f}")
else:
    print(f"  Final Yield (weather-adjusted): {Y_final:.2f}")
