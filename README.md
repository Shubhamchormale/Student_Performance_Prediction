# Student Performance Prediction

A Flask web application that predicts student performance scores (0–100) based on student study habits using a machine learning model.

## Features
- Predicts student scores (clamped between 0 and 100) via a web form
- Validates user input and returns clear error messages (`400 Bad Request`) for invalid or missing values
- Pre-trained model and scaler saved with pickle (`model.pkl`, `scaler.pkl`)
- Simple web interface built with Flask and HTML templates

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
- **Model Algorithm:** [e.g., Linear Regression / Random Forest / etc.]

## Dataset & Input Features
- **Dataset:** `[Add full filename and source]`
- **Input Features:**
  - `[Feature 1]`
  - `[Feature 2]`
  - `[Feature 3]`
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
- **Metric:** [e.g., R² Score / MAE / RMSE]
- **Score:** [Add your test score here]

## Author
- **Shubham Chormale**
