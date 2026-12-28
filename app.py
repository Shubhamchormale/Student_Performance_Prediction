from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

features = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "AI_Tools_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Previous_GPA",
    "AI_Usage_Purpose_Concept Understanding",
    "AI_Usage_Purpose_Direct Assignment Solving",
    "AI_Usage_Purpose_Not Used",
    "AI_Usage_Purpose_Summarization"
]

ai_categories = [
    "Concept Understanding",
    "Direct Assignment Solving",
    "Not Used",
    "Summarization"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        ai_hours = float(request.form["ai_hours"])
        sleep_hours = float(request.form["sleep_hours"])
        previous_gpa = float(request.form["previous_gpa"])
        ai_purpose = request.form["ai_purpose"]

        # Validate input
        if not (
            0 <= study_hours <= 24
            and 0 <= attendance <= 100
            and 0 <= ai_hours <= 24
            and 0 <= sleep_hours <= 24
            and 0 <= previous_gpa <= 10
        ):
            raise ValueError("Please enter values within the allowed ranges.")

        if ai_purpose not in ai_categories:
            raise ValueError("Invalid AI usage purpose.")

        # Prepare input data
        input_data = {
            "Study_Hours_Per_Day": study_hours,
            "Attendance_Percentage": attendance,
            "AI_Tools_Usage_Hours": ai_hours,
            "Sleep_Hours_Per_Night": sleep_hours,
            "Previous_GPA": previous_gpa
        }

        # One-hot encoding
        for category in ai_categories:

            column = "AI_Usage_Purpose_" + category

            input_data[column] = int(ai_purpose == category)

        # Convert input to DataFrame
        input_df = pd.DataFrame([input_data])

        input_df = input_df[features]

        # Scale input
        scaled_data = scaler.transform(input_df)

        # Predict score
        prediction = model.predict(scaled_data)[0]

        # Keep displayed score between 0 and 100
        prediction = max(0, min(100, prediction))

        return render_template(
            "index.html",
            prediction=round(prediction, 2)
        )

    except (ValueError, KeyError) as error:

        return render_template(
            "index.html",
            error=str(error)
        ), 400


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
    



    

    