from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("mental_health_model.pkl")
scaler = joblib.load("scaler.pkl")
import os

print("Running from:", os.path.abspath(__file__))
print("Scaler features:", scaler.n_features_in_)
print("Model features:", model.n_features_in_)
# للتأكد إن الملفات الجديدة هي اللي بتتقري
print("Scaler features:", scaler.n_features_in_)
print("Model features:", model.n_features_in_)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    gender = float(request.form["gender"])
    daily_social_media_hours = float(request.form["daily_social_media_hours"])
    platform_usage = float(request.form["platform_usage"])
    sleep_hours = float(request.form["sleep_hours"])
    screen_time_before_sleep = float(request.form["screen_time_before_sleep"])
    academic_performance = float(request.form["academic_performance"])
    physical_activity = float(request.form["physical_activity"])
    social_interaction_level = float(request.form["social_interaction_level"])
    stress_level = float(request.form["stress_level"])
    anxiety_level = float(request.form["anxiety_level"])
    addiction_level = float(request.form["addiction_level"])

    data = np.array([[
        age,
        gender,
        daily_social_media_hours,
        platform_usage,
        sleep_hours,
        screen_time_before_sleep,
        academic_performance,
        physical_activity,
        social_interaction_level,
        stress_level,
        anxiety_level,
        addiction_level
    ]])

    # Scale the input
    data = scaler.transform(data)

    # Prediction
    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "Depression Detected"
    else:
        result = "No Depression"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)