from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

model = joblib.load("disease_model.pkl")
scaler = joblib.load("scaler.pkl")

FEATURES = [
    "Region_Encoded", "Year", "Epidemiological_Week",
    "Avg_Temp", "Rainfall", "Sanitation_Index",
    "Malaria_Cases", "Cholera_Cases", "Typhoid_Cases", "Total_Cases"
]

@app.route("/")
def home():
    return "Disease Outbreak Prediction API is running! ✅"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    df = pd.DataFrame([data])
    scaled = scaler.transform(df[FEATURES])
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]
    return jsonify({
        "prediction": int(pred),
        "label": "Outbreak" if pred == 1 else "No Outbreak",
        "outbreak_probability": round(float(prob), 4)
    })

if __name__ == "__main__":
    app.run(debug=True)