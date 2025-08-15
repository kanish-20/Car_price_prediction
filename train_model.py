import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import sklearn
import joblib

# --------- Paths ----------
CSV_PATH = "CarPrice_Assignment.csv"                    # put your dataset file name here
MODEL_PATH = "lasso_car_price.pkl"       # saved model
CHOICES_PATH = "choices.json"            # for populating dropdowns in the form

# --------- Load CSV robustly (handles commas/tabs/extra spaces) ----------
def load_cars(csv_path: str) -> pd.DataFrame:
    # First try normal CSV
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        # Fall back to regex split on commas or tabs
        df = pd.read_csv(csv_path, engine="python", sep=r"[\t,]+")
    # Strip whitespace from column names
    df.columns = [c.strip() for c in df.columns]
    # Strip whitespace in string columns
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df

df = load_cars(CSV_PATH)

# --------- Validate required columns ----------
required_cols = ["Car_Name", "Car_Color", "Fuel_Type", "Owner_Type", "Price"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(
        f"Missing required columns: {missing}\n"
        f"Found columns: {list(df.columns)}\n"
        f"Expected at least: {required_cols}"
    )

# Keep only the 4 categorical inputs for the model
X = df[["Car_Name", "Car_Color", "Fuel_Type", "Owner_Type"]].copy()
y = pd.to_numeric(df["Price"], errors="coerce")

# Drop rows with missing target
keep = y.notna()
X, y = X[keep], y[keep]

# --------- Save unique choices for dropdowns ----------
choices = {
    "car_name": sorted(X["Car_Name"].dropna().astype(str).unique().tolist()),
    "car_color": sorted(X["Car_Color"].dropna().astype(str).unique().tolist()),
    "fuel_type": sorted(X["Fuel_Type"].dropna().astype(str).unique().tolist()),
    "owner_type": sorted(X["Owner_Type"].dropna().astype(str).unique().tolist()),
}
Path(CHOICES_PATH).write_text(json.dumps(choices, ensure_ascii=False, indent=2), encoding="utf-8")

# --------- OneHotEncoder compatibility (sklearn >=1.2 uses sparse_output) ----------
def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # Older sklearn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

ohe = make_ohe()

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", ohe, ["Car_Name", "Car_Color", "Fuel_Type", "Owner_Type"])
    ],
    remainder="drop"
)

# Use LassoCV to auto-select alpha (works better on small data)
model = Pipeline(steps=[
    ("prep", preprocessor),
    ("reg", LassoCV(cv=min(5, max(2, len(X) // 3)), random_state=42, n_alphas=100, max_iter=10000))
])

# --------- Fit the model ----------
model.fit(X, y)

# --------- Save model ----------
joblib.dump(model, MODEL_PATH)

best_alpha = model.named_steps["reg"].alpha_
print(f"✅ Trained LassoCV (sklearn {sklearn.__version__}) | best alpha = {best_alpha:.6f}")
print(f"💾 Saved model → {MODEL_PATH}")
print(f"📄 Saved choices → {CHOICES_PATH}")

