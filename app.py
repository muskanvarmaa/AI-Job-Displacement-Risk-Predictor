"""
Streamlit Dashboard — AI Job Displacement Risk Predictor
Project: Impact Analysis and Risk Prediction of Job Replacement due to AI
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import os

# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Job Displacement Risk Predictor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 800;
        color: #1a237e; text-align: center;
        padding: 10px 0 4px 0;
    }
    .sub-title {
        font-size: 1rem; color: #555;
        text-align: center; margin-bottom: 20px;
    }
    .risk-high   { background:#ffebee; border-left:6px solid #e53935;
                   padding:16px 20px; border-radius:8px; }
    .risk-medium { background:#fff8e1; border-left:6px solid #fb8c00;
                   padding:16px 20px; border-radius:8px; }
    .risk-low    { background:#e8f5e9; border-left:6px solid #43a047;
                   padding:16px 20px; border-radius:8px; }
    .metric-card { background:#f8f9fa; padding:14px;
                   border-radius:8px; text-align:center; }
    .section-header { font-size:1.15rem; font-weight:700;
                      color:#1a237e; margin:16px 0 8px 0; }
</style>
""", unsafe_allow_html=True)

# ── Load Model & Preprocessors ────────────────────────────────────────────
@st.cache_resource
def load_model():
    model        = joblib.load('models/random_forest_model.pkl')
    scaler       = joblib.load('models/scaler.pkl')
    le_task      = joblib.load('models/le_task.pkl')
    le_education = joblib.load('models/le_education.pkl')
    le_industry  = joblib.load('models/le_industry.pkl')
    le_target    = joblib.load('models/le_target.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
    return model, scaler, le_task, le_education, le_industry, le_target, feature_cols

model, scaler, le_task, le_education, le_industry, le_target, feature_cols = load_model()

@st.cache_data
def load_data():
    return pd.read_csv('job_displacement_dataset.csv')

df = load_data()

# ── Header ────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🤖 AI Job Displacement Risk Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Impact Analysis and Risk Prediction of Job Replacement due to Artificial Intelligence</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Sidebar — User Input ──────────────────────────────────────────────────
st.sidebar.title("📋 Job Details")
st.sidebar.markdown("Fill in the job details to predict displacement risk.")

industry_options = sorted(df['industry_sector'].unique())
education_options = ['High School', 'Bachelor', 'Master', 'PhD']
task_options = ['Routine', 'Non-Routine']

industry   = st.sidebar.selectbox("🏭 Industry Sector",     industry_options, index=0)
education  = st.sidebar.selectbox("🎓 Education Level",     education_options, index=1)
task_type  = st.sidebar.radio("⚙️ Primary Task Type",      task_options)
salary     = st.sidebar.slider("💰 Annual Salary (USD)",    10000, 200000, 55000, step=1000,
                                format="$%d")
experience = st.sidebar.slider("📅 Years of Experience",    0, 30, 3)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Advanced Features")
routine_ratio = st.sidebar.slider("Routine Task Ratio",     0.0, 1.0, 0.5, 0.01)
cognitive     = st.sidebar.slider("Cognitive Complexity",   0.0, 1.0, 0.5, 0.01)
social        = st.sidebar.slider("Social Interaction",     0.0, 1.0, 0.5, 0.01)
creativity    = st.sidebar.slider("Creativity Index",       0.0, 1.0, 0.5, 0.01)
physical      = st.sidebar.slider("Physical Dexterity",     0.0, 1.0, 0.3, 0.01)

predict_btn = st.sidebar.button("🔍 Predict Risk", type="primary", use_container_width=True)

# ── Prediction Logic ──────────────────────────────────────────────────────
def make_prediction(industry, education, task_type, salary, experience,
                    routine_ratio, cognitive, social, creativity, physical):
    try:
        task_enc      = le_task.transform([task_type])[0]
        education_enc = le_education.transform([education])[0]
        industry_enc  = le_industry.transform([industry])[0]
    except ValueError:
        task_enc, education_enc, industry_enc = 0, 1, 0

    salary_log      = np.log1p(salary)
    experience_log  = np.log1p(experience)
    automation_score = (routine_ratio * 0.4 +
                        (1 - cognitive) * 0.3 +
                        (1 - creativity) * 0.2 +
                        (1 - social) * 0.1)
    salary_x_edu    = salary_log * education_enc

    input_data = pd.DataFrame([[
        task_enc, salary_log, education_enc, experience_log, industry_enc,
        routine_ratio, cognitive, social, creativity, physical,
        automation_score, salary_x_edu
    ]], columns=feature_cols)

    input_scaled = scaler.transform(input_data)
    prediction   = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    risk_label   = le_target.inverse_transform([prediction])[0]
    prob_dict    = dict(zip(le_target.classes_, probabilities))
    return risk_label, prob_dict

# ── Main Layout ───────────────────────────────────────────────────────────
col1, col2 = st.columns([1.1, 0.9])

with col1:
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Records",   f"{len(df):,}")
    k2.metric("Industry Sectors", df['industry_sector'].nunique())
    k3.metric("Unique Job Roles", df['job_title'].nunique())
    k4.metric("Model Accuracy",  "83.6%")

    # Risk distribution chart
    st.markdown('<div class="section-header">🗂️ Risk Distribution by Industry</div>', unsafe_allow_html=True)
    pivot = df.groupby(['industry_sector','risk_label']).size().unstack(fill_value=0)
    for col_miss in ['High','Medium','Low']:
        if col_miss not in pivot.columns:
            pivot[col_miss] = 0
    pivot = pivot[['High','Medium','Low']]

    fig, ax = plt.subplots(figsize=(9, 4))
    pivot.plot(kind='barh', ax=ax, stacked=True,
               color={'High':'#e53935','Medium':'#fb8c00','Low':'#43a047'})
    ax.set_xlabel('Number of Jobs', fontsize=10)
    ax.set_title('Job Risk Distribution by Industry', fontsize=12, fontweight='bold')
    ax.legend(title='Risk', loc='lower right', fontsize=9)
    ax.tick_params(axis='y', labelsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Feature importance chart
    st.markdown('<div class="section-header">🏆 Top Feature Importances</div>', unsafe_allow_html=True)
    importances = model.feature_importances_
    feat_df = pd.DataFrame({'Feature': feature_cols, 'Importance': importances})
    feat_df = feat_df.sort_values('Importance', ascending=True).tail(8)

    fig2, ax2 = plt.subplots(figsize=(9, 4))
    colors2 = ['#1565C0' if i >= 5 else '#90CAF9' for i in range(len(feat_df))]
    ax2.barh(feat_df['Feature'], feat_df['Importance'], color=colors2)
    ax2.set_xlabel('Importance Score', fontsize=10)
    ax2.set_title('Top 8 Feature Importances (MDI)', fontsize=12, fontweight='bold')
    for i, (_, row) in enumerate(feat_df.iterrows()):
        ax2.text(row['Importance'] + 0.001, i,
                 f"{row['Importance']:.3f}", va='center', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

with col2:
    st.markdown('<div class="section-header">🎯 Risk Prediction Result</div>', unsafe_allow_html=True)

    if predict_btn:
        risk_label, prob_dict = make_prediction(
            industry, education, task_type, salary, experience,
            routine_ratio, cognitive, social, creativity, physical
        )

        # Color and icon
        color_map = {'High': 'risk-high', 'Medium': 'risk-medium', 'Low': 'risk-low'}
        icon_map  = {'High': '🔴', 'Medium': '🟡', 'Low': '🟢'}
        advice_map = {
            'High':   'This role has HIGH automation risk. Skills like creativity, leadership and critical thinking can reduce vulnerability.',
            'Medium': 'This role has MODERATE automation risk. Upskilling in digital tools can improve job security.',
            'Low':    'This role has LOW automation risk. Roles requiring high human judgment are relatively safe.'
        }

        css_class = color_map[risk_label]
        st.markdown(f"""
        <div class="{css_class}">
            <h2 style="margin:0">{icon_map[risk_label]} {risk_label} Risk</h2>
            <p style="margin:8px 0 0 0; font-size:0.95rem">{advice_map[risk_label]}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Confidence gauge
        st.markdown("**Prediction Confidence**")
        fig3, ax3 = plt.subplots(figsize=(7, 1.2))
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        ax3.axis('off')
        left = 0
        for label, color in [('High','#e53935'),('Medium','#fb8c00'),('Low','#43a047')]:
            val = prob_dict.get(label, 0)
            ax3.barh(0.5, val, left=left, height=0.5, color=color, alpha=0.85)
            if val > 0.06:
                ax3.text(left + val/2, 0.5, f"{label}\n{val*100:.1f}%",
                         ha='center', va='center', fontsize=9,
                         color='white', fontweight='bold')
            left += val
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

        # Probability breakdown
        st.markdown("**Class Probabilities**")
        p1, p2, p3 = st.columns(3)
        p1.metric("🔴 High",   f"{prob_dict.get('High',0)*100:.1f}%")
        p2.metric("🟡 Medium", f"{prob_dict.get('Medium',0)*100:.1f}%")
        p3.metric("🟢 Low",    f"{prob_dict.get('Low',0)*100:.1f}%")

        # Input summary
        st.markdown("---")
        st.markdown("**Your Input Summary**")
        summary = {
            'Industry':      industry,
            'Education':     education,
            'Task Type':     task_type,
            'Salary (USD)':  f"${salary:,}",
            'Experience':    f"{experience} yrs",
            'Routine Ratio': f"{routine_ratio:.2f}",
        }
        st.table(pd.DataFrame(summary.items(), columns=['Field','Value']))

    else:
        st.info("👈 Fill in the job details on the left sidebar and click **Predict Risk** to get the result.")

        # Salary distribution chart
        st.markdown('<div class="section-header">💰 Salary Distribution by Risk Level</div>', unsafe_allow_html=True)
        fig4, axes4 = plt.subplots(1, 3, figsize=(8, 4), sharey=True)
        c = {'High':'#e53935','Medium':'#fb8c00','Low':'#43a047'}
        for i, lbl in enumerate(['High','Medium','Low']):
            data = df[df['risk_label']==lbl]['annual_salary_usd']
            axes4[i].boxplot(data, patch_artist=True,
                boxprops=dict(facecolor=c[lbl], alpha=0.75))
            axes4[i].set_title(f'{lbl} Risk', fontweight='bold')
            axes4[i].yaxis.set_major_formatter(
                plt.FuncFormatter(lambda x,_: f'${int(x/1000)}K'))
        fig4.suptitle('Salary vs Risk Level', fontsize=12, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()

        # Task type breakdown
        st.markdown('<div class="section-header">⚙️ Task Type vs Risk</div>', unsafe_allow_html=True)
        task_risk = df.groupby(['task_type','risk_label']).size().unstack(fill_value=0)
        fig5, ax5 = plt.subplots(figsize=(6, 3.5))
        task_risk.plot(kind='bar', ax=ax5, rot=0,
            color={'High':'#e53935','Medium':'#fb8c00','Low':'#43a047'})
        ax5.set_xlabel('Task Type', fontsize=10)
        ax5.set_ylabel('Count', fontsize=10)
        ax5.set_title('Task Type vs Risk Level', fontsize=12, fontweight='bold')
        ax5.legend(title='Risk Level', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close()

# ── Footer ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Project: Impact Analysis & Risk Prediction of Job Replacement due to AI &nbsp;|&nbsp; "
    "Dept. of Computer Engineering &nbsp;|&nbsp; JSPM Narhe Technical Campus</small></center>",
    unsafe_allow_html=True
)
