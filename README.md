# Student Performance Prediction

A Flask web application that predicts student performance scores (0–100) based on student study habits using a machine learning model.

# Problem Type

* Machine Learning --> Supervised Learning Model 
* Task --> Regression (outcome in Percentage
* Domain: Education Technology (EdTech)
* Technical Domain: Data Science and Machine Learning
* Subdomain: Predictive Analytics
* Problem Type: Supervised Machine Learning (Regression)
* Target Value Final_Exam_Score



Built an end-to-end ML regression pipeline on 5,000 student records to predict final exam scores (0–100) from study habits, attendance, sleep, previous GPA, and AI tool usage.

Performed EDA, median imputation, one-hot encoding (9 features), and StandardScaler normalization; benchmarked 5 regression models and selected Linear Regression, achieving R² = 83.98% and MAE = 3.80 (outperforming SVR at 81.33%, Random Forest at 81.06%, KNN at 75.63%, and Decision Tree at 63.49%).

Identified key drivers of performance: daily study hours correlated most strongly (r = 0.81), and using AI for Concept Understanding (r = 0.22) outperformed Direct Assignment Solving (r = −0.15).

Deployed the serialized model (model.pkl, scaler.pkl) as a Flask web app (POST /predict) with input range validation, error handling, and bounded predictions.


## Project Structure
```text
Student_Performance_prediction/
├── templates/
│   └── index.html              # Frontend web interface
├── app.py                      # Flask server and /predict route
├── train_model.py              # Script to train and save the model & scaler
├── stdp.py                     # [Add brief description of stdp.py]
├── model.pkl                   # Trained ML model
├── scaler.pkl                  # Saved feature scaler
├── requirements.txt            # Python dependencies
├── [dataset-filename].csv      # Dataset (student_study_habits_ai_...)
└── .gitignore
```

## Tech Stack
- **Backend:** Python, Flask
- **Frontend:** HTML (`templates/index.html`)
- **Machine Learning:** [e.g., scikit-learn, pandas, numpy]
- **Model Algorithm:** Linear Regression,Decision Tree Regressor,Random Forest Regressor,Support Vector Regression (SVR)

## Dataset & Input Features
- **Dataset:** 
- **Input Features:**
[ "Study_Hours_Per_Day","Attendance_Percentage","AI_Tools_Usage_Hours","Sleep_Hours_Per_Night","Previous_GPA","AI_Usage_Purpose_Concept Understanding","AI_Usage_Purpose_Direct Assignment Solving","AI_Usage_Purpose_Not Used","AI_Usage_Purpose_Summarization"]
- **Target:** Student performance score (0–100)

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR-USERNAME/Student_Performance_prediction.git
cd Student_Performance_prediction
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Retrain the model
```bash
python train_model.py
```

### 5. Run the Flask app
```bash
python app.py
```
Then open `http://127.0.0.1:5001` in your browser.

## Endpoints
| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the home page with the prediction form |
| `POST` | `/predict` | Accepts form inputs and returns the predicted score (0–100) |

## Model Performance
- **Metric:** Linear Regression R2 Score 83.982188, MAE 3.803116


## Author
- **Shubham Chormale**
