import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Load dataset
df = pd.read_csv("student_study_habits_ai_impact.csv")

# Handle missing values
df = df.fillna(df.median(numeric_only=True))

# Convert categorical column into numerical columns
df = pd.get_dummies(
    df,
    columns=["AI_Usage_Purpose"],
    dtype=int
)

# Input features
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

X = df[features]
y = df["Final_Exam_Score"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale input features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Evaluate model
predictions = model.predict(X_test_scaled)

print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Save model and scaler
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved successfully!")