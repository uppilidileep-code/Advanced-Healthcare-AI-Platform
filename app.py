from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained machine learning model
model = joblib.load("models/health_risk_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        age = float(request.form["age"])
        gender = request.form["gender"]
        height = float(request.form["height"])
        weight = float(request.form["weight"])
        blood_pressure = float(request.form["blood_pressure"])
        heart_rate = float(request.form["heart_rate"])
        blood_sugar = float(request.form["blood_sugar"])
        cholesterol = float(request.form["cholesterol"])
        smoking = int(request.form["smoking"])
        family_history = int(request.form["family_history"])

        # Calculate BMI
        bmi = weight / ((height / 100) ** 2)

        # Prepare input for ML model
        patient_data = {
            "Age": age,
            "Height_cm": height,
            "Weight_kg": weight,
            "Blood_Pressure": blood_pressure,
            "Heart_Rate": heart_rate,
            "Blood_Sugar": blood_sugar,
            "Cholesterol": cholesterol,
            "Smoking": smoking,
            "Family_History": family_history,
            "BMI": bmi,
            "Gender_Male": 1 if gender == "Male" else 0
        }

        patient_df = pd.DataFrame([patient_data])

        # Predict health risk
        prediction = model.predict(patient_df)[0]

        if prediction == 1:
            result = "Higher Health Risk"
        else:
            result = "Lower Health Risk"

        return render_template(
            "result.html",
            prediction=result,
            bmi=round(bmi, 2)
        )

    except Exception as error:
        return f"Prediction Error: {error}", 400


if __name__ == "__main__":
    app.run(debug=True)