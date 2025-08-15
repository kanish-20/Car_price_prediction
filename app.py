from flask import Flask, render_template, request
import joblib
import pandas as pd
import json

MODEL_PATH = "lasso_car_price.pkl"
CHOICES_PATH = "choices.json"

app = Flask(__name__)

# Load model and dropdown choices
model = joblib.load(MODEL_PATH)
with open(CHOICES_PATH, "r", encoding="utf-8") as f:
    choices = json.load(f)

FEATURES = ["Car_Name", "Car_Color", "Fuel_Type", "Owner_Type"]

@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        car_names=choices["car_name"],
        car_colors=choices["car_color"],
        fuel_types=choices["fuel_type"],
        owner_types=choices["owner_type"],
        prediction=None
    )

@app.route("/predict", methods=["POST"])
def predict():
    car_name = request.form.get("car_name")
    car_color = request.form.get("car_color")
    fuel_type = request.form.get("fuel_type")
    owner_type = request.form.get("owner_type")

    # Build input row
    input_df = pd.DataFrame([{
        "Car_Name": car_name,
        "Car_Color": car_color,
        "Fuel_Type": fuel_type,
        "Owner_Type": owner_type
    }], columns=FEATURES)

    price = float(model.predict(input_df)[0])

    return render_template(
        "index.html",
        car_names=choices["car_name"],
        car_colors=choices["car_color"],
        fuel_types=choices["fuel_type"],
        owner_types=choices["owner_type"],
        prediction=f"Estimated Price: ₹{price:,.0f}"
    )

if __name__ == "__main__":
    app.run(debug=True)
