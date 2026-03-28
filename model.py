"""
AI-Driven Job Displacement Risk Prediction
==========================================
Random Forest Classifier — Full ML Pipeline
Project: Impact Analysis and Risk Prediction of Job Replacement due to AI
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # headless mode
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, cohen_kappa_score)
from sklearn.inspection import permutation_importance
import joblib
import os

# ── Create output folders ─────────────────────────────────────────────────
os.makedirs('models',  exist_ok=True)
os.makedirs('charts',  exist_ok=True)
os.makedirs('outputs', exist_ok=True)

print("=" * 60)
print("  JOB DISPLACEMENT RISK PREDICTION — ML PIPELINE")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# STEP 1: LOAD AND INSPECT DATA
# ─────────────────────────────────────────────────────────────
print("\n[STEP 1] Loading dataset...")
df = pd.read_csv('job_displacement_dataset.csv')
print(f"  Shape       : {df.shape}")
print(f"  Columns     : {list(df.columns)}")
print(f"\n  Class Distribution:\n{df['risk_label'].value_counts()}")
print(f"\n  Missing values:\n{df.isnull().sum()}")

# ─────────────────────────────────────────────────────────────
# STEP 2: DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Preprocessing data...")

# Encode categorical features
le_task      = LabelEncoder()
le_education = LabelEncoder()
le_industry  = LabelEncoder()
le_target    = LabelEncoder()

df['task_type_enc']      = le_task.fit_transform(df['task_type'])
df['education_enc']      = le_education.fit_transform(df['education_level'])
df['industry_enc']       = le_industry.fit_transform(df['industry_sector'])
df['risk_encoded']       = le_target.fit_transform(df['risk_label'])

# Feature engineering
df['salary_log']         = np.log1p(df['annual_salary_usd'])
df['experience_log']     = np.log1p(df['experience_years'])
df['automation_score']   = (df['routine_task_ratio'] * 0.4 +
                            (1 - df['cognitive_complexity']) * 0.3 +
                            (1 - df['creativity_index']) * 0.2 +
                            (1 - df['social_interaction']) * 0.1)
df['salary_x_education'] = df['salary_log'] * df['education_enc']

print("  Label encoding done")
print(f"  Risk classes: {list(le_target.classes_)}")

# ─────────────────────────────────────────────────────────────
# STEP 3: FEATURE SELECTION
# ─────────────────────────────────────────────────────────────
feature_cols = [
    'task_type_enc',
    'salary_log',
    'education_enc',
    'experience_log',
    'industry_enc',
    'routine_task_ratio',
    'cognitive_complexity',
    'social_interaction',
    'creativity_index',
    'physical_dexterity',
    'automation_score',
    'salary_x_education',
]

X = df[feature_cols]
y = df['risk_encoded']

print(f"\n[STEP 3] Feature set: {len(feature_cols)} features")

# ─────────────────────────────────────────────────────────────
# STEP 4: TRAIN-TEST SPLIT + SCALING
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Train-test split (80/20, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"  Train size : {X_train_sc.shape[0]}")
print(f"  Test size  : {X_test_sc.shape[0]}")

# ─────────────────────────────────────────────────────────────
# STEP 5: BASELINE MODEL
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Training baseline Random Forest...")
rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
rf_base.fit(X_train_sc, y_train)
base_acc = accuracy_score(y_test, rf_base.predict(X_test_sc))
print(f"  Baseline Accuracy: {base_acc:.4f} ({base_acc*100:.1f}%)")

# ─────────────────────────────────────────────────────────────
# STEP 6: HYPERPARAMETER TUNING (GridSearchCV)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 6] GridSearchCV hyperparameter tuning (5-fold CV)...")
param_grid = {
    'n_estimators': [100, 200],
    'max_depth':    [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf':  [1, 2],
    'max_features': ['sqrt'],
}
grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring='accuracy',
    n_jobs=-1, verbose=0
)
grid.fit(X_train_sc, y_train)

best_rf   = grid.best_estimator_
best_params = grid.best_params_
best_cv   = grid.best_score_
print(f"  Best Params : {best_params}")
print(f"  Best CV Acc : {best_cv:.4f} ({best_cv*100:.1f}%)")

# ─────────────────────────────────────────────────────────────
# STEP 7: EVALUATION ON TEST SET
# ─────────────────────────────────────────────────────────────
print("\n[STEP 7] Evaluating tuned model on test set...")
y_pred  = best_rf.predict(X_test_sc)
y_proba = best_rf.predict_proba(X_test_sc)

test_acc = accuracy_score(y_test, y_pred)
kappa    = cohen_kappa_score(y_test, y_pred)
cm       = confusion_matrix(y_test, y_pred)

print(f"\n  Test Accuracy  : {test_acc:.4f} ({test_acc*100:.1f}%)")
print(f"  Cohen's Kappa  : {kappa:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=le_target.classes_))

# ─────────────────────────────────────────────────────────────
# STEP 8: VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
print("\n[STEP 8] Generating charts...")

# -- 8a: Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(cm, cmap='Blues')
plt.colorbar(im, ax=ax)
ax.set_xticks(range(len(le_target.classes_)))
ax.set_yticks(range(len(le_target.classes_)))
ax.set_xticklabels(le_target.classes_, fontsize=12)
ax.set_yticklabels(le_target.classes_, fontsize=12)
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('True Label', fontsize=12)
ax.set_title('Confusion Matrix — Random Forest', fontsize=14, fontweight='bold')
for i in range(len(le_target.classes_)):
    for j in range(len(le_target.classes_)):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                fontsize=14, color='white' if cm[i,j] > cm.max()/2 else 'black')
plt.tight_layout()
plt.savefig('charts/confusion_matrix.png', dpi=150)
plt.close()

# -- 8b: Feature Importance (MDI)
importances = best_rf.feature_importances_
feat_df = pd.DataFrame({'Feature': feature_cols, 'Importance': importances})
feat_df = feat_df.sort_values('Importance', ascending=True)

colors = ['#1565C0' if i >= len(feat_df)-3 else '#64B5F6'
          for i in range(len(feat_df))]
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(feat_df['Feature'], feat_df['Importance'], color=colors)
ax.set_xlabel('Feature Importance (MDI)', fontsize=12)
ax.set_title('Random Forest — Feature Importance', fontsize=14, fontweight='bold')
ax.axvline(x=feat_df['Importance'].mean(), color='red',
           linestyle='--', alpha=0.7, label='Mean Importance')
ax.legend(fontsize=10)
for bar, val in zip(bars, feat_df['Importance']):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('charts/feature_importance.png', dpi=150)
plt.close()

# -- 8c: Risk Distribution by Industry
industry_risk = df.groupby(['industry_sector','risk_label']).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(12, 6))
industry_risk.plot(kind='bar', ax=ax,
    color={'High':'#e53935','Medium':'#fb8c00','Low':'#43a047'})
ax.set_xlabel('Industry Sector', fontsize=11)
ax.set_ylabel('Number of Jobs', fontsize=11)
ax.set_title('Job Displacement Risk by Industry Sector', fontsize=14, fontweight='bold')
ax.legend(title='Risk Level')
plt.xticks(rotation=35, ha='right')
plt.tight_layout()
plt.savefig('charts/risk_by_sector.png', dpi=150)
plt.close()

# -- 8d: Salary vs Risk Boxplot
fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
colors = {'High':'#e53935','Medium':'#fb8c00','Low':'#43a047'}
for i, label in enumerate(['High','Medium','Low']):
    data = df[df['risk_label']==label]['annual_salary_usd']
    axes[i].boxplot(data, patch_artist=True,
        boxprops=dict(facecolor=colors[label], alpha=0.7))
    axes[i].set_title(f'{label} Risk', fontsize=13, fontweight='bold')
    axes[i].set_ylabel('Annual Salary (USD)' if i==0 else '', fontsize=11)
    axes[i].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f'${int(x):,}'))
fig.suptitle('Salary Distribution by Risk Level', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('charts/salary_vs_risk.png', dpi=150)
plt.close()

print("  Charts saved: confusion_matrix, feature_importance, risk_by_sector, salary_vs_risk")

# ─────────────────────────────────────────────────────────────
# STEP 9: SAVE MODEL & PREPROCESSORS
# ─────────────────────────────────────────────────────────────
print("\n[STEP 9] Saving model and preprocessors...")
joblib.dump(best_rf,      'models/random_forest_model.pkl')
joblib.dump(scaler,       'models/scaler.pkl')
joblib.dump(le_task,      'models/le_task.pkl')
joblib.dump(le_education, 'models/le_education.pkl')
joblib.dump(le_industry,  'models/le_industry.pkl')
joblib.dump(le_target,    'models/le_target.pkl')
joblib.dump(feature_cols, 'models/feature_cols.pkl')

# Save evaluation summary
with open('outputs/model_evaluation.txt', 'w') as f:
    f.write("MODEL EVALUATION REPORT\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Baseline Accuracy : {base_acc*100:.1f}%\n")
    f.write(f"Best CV Accuracy  : {best_cv*100:.1f}%\n")
    f.write(f"Test Accuracy     : {test_acc*100:.1f}%\n")
    f.write(f"Cohen's Kappa     : {kappa:.4f}\n")
    f.write(f"Best Parameters   : {best_params}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred,
            target_names=le_target.classes_))

print("  Model saved: models/random_forest_model.pkl")
print("  Report saved: outputs/model_evaluation.txt")

print("\n" + "=" * 60)
print(f"  PIPELINE COMPLETE!")
print(f"  Baseline Accuracy : {base_acc*100:.1f}%")
print(f"  Tuned Accuracy    : {test_acc*100:.1f}%")
print(f"  Cohen's Kappa     : {kappa:.4f}")
print("=" * 60)
