# AI Job Displacement Risk Predictor
## Impact Analysis and Risk Prediction of Job Replacement due to Artificial Intelligence

---

## 📁 Project Structure

```
project/
│
├── job_displacement_dataset.csv   ← Dataset (726 job records)
├── model.py                       ← ML pipeline (train + evaluate)
├── app.py                         ← Streamlit Dashboard
├── requirements.txt               ← Dependencies
│
├── models/                        ← Saved model files (auto-created)
│   ├── random_forest_model.pkl
│   ├── scaler.pkl
│   ├── le_task.pkl
│   ├── le_education.pkl
│   ├── le_industry.pkl
│   ├── le_target.pkl
│   └── feature_cols.pkl
│
├── charts/                        ← Saved charts (auto-created)
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── risk_by_sector.png
│   └── salary_vs_risk.png
│
└── outputs/
    └── model_evaluation.txt       ← Model report
```

---

## ⚙️ Setup Instructions

### Step 1 — Install Python (if not already)
Download Python 3.10+ from https://www.python.org

### Step 2 — Install dependencies
Open terminal/command prompt in the project folder and run:
```
pip install -r requirements.txt
```

### Step 3 — Train the Model
```
python model.py
```
This will:
- Load and preprocess the dataset
- Train a Random Forest Classifier
- Tune hyperparameters using GridSearchCV
- Save the model and evaluation report

### Step 4 — Run the Streamlit Dashboard
```
streamlit run app.py
```
Then open your browser at: **http://localhost:8501**

---

## 📊 Model Performance
| Metric           | Score  |
|------------------|--------|
| Baseline Accuracy| 83.6%  |
| Test Accuracy    | 83.6%  |
| Cohen's Kappa    | 0.73   |
| Low Risk F1      | 0.98   |
| High Risk F1     | 0.80   |
| Medium Risk F1   | 0.52   |

---

## 🔍 Features Used
1. task_type_enc         — Routine vs Non-Routine (encoded)
2. salary_log            — Log-transformed annual salary
3. education_enc         — Education level (encoded)
4. experience_log        — Log-transformed years of experience
5. industry_enc          — Industry sector (encoded)
6. routine_task_ratio    — Proportion of routine tasks (0–1)
7. cognitive_complexity  — Cognitive demand score (0–1)
8. social_interaction    — Social skill requirement (0–1)
9. creativity_index      — Creativity requirement (0–1)
10. physical_dexterity   — Physical skill requirement (0–1)
11. automation_score     — Composite automation risk score
12. salary_x_education   — Interaction: salary × education

---

## 📚 Technology Stack
- **Python 3.10**
- **Pandas** — Data manipulation
- **NumPy** — Numerical computation
- **Scikit-learn** — Random Forest, GridSearchCV, metrics
- **Matplotlib** — Charts and visualizations
- **Streamlit** — Interactive web dashboard
- **Joblib** — Model serialization
