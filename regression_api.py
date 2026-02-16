from flask import Flask, request, jsonify
import tensorflow as tf
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load model & transformer
model = tf.keras.models.load_model("model.h5")
ct = joblib.load("column_transformer.pkl")


def categorize_risk(charges):
    if charges < 10000:
        return "Low Cost"
    elif charges < 20000:
        return "Medium Cost"
    else:
        return "High Cost"


@app.route("/")
def home():
    return jsonify({
        "message": "Insurance Cost Prediction API is running"
    })


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    try:
        # Convert input ke DataFrame
        input_df = pd.DataFrame({
            "age": [data["age"]],
            "sex": [data["sex"]],
            "bmi": [data["bmi"]],
            "children": [data["children"]],
            "smoker": [data["smoker"]],
            "region": [data["region"]]
        })

        # Transform
        input_normal = ct.transform(input_df)

        # Predict
        prediction = model.predict(input_normal)[0][0]

        # Buat response deskriptif
        response = {
            "input_data": data,
            "predicted_charges": float(round(prediction, 2)),
            "risk_category": categorize_risk(prediction),
            "description": f"Berdasarkan data yang diberikan, estimasi biaya asuransi adalah sekitar ${round(prediction,2)} per tahun."
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
