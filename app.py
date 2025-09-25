import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="🎓 AI Dropout Predictor", layout="wide")
st.markdown("""
<style>
body, .main, .stApp, [data-testid="stSidebar"] {
    background-color: #101425 !important;
    color: #74f9ff !important;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.hero-card {
    background: linear-gradient(120deg, #181f25 65%, #6148ff 100%);
    border-radius: 29px;
    padding: 35px;
    margin-bottom: 28px;
    box-shadow: 0 0 34px #70f3ff99, 0 0 92px #a993ff44;
    color: #f3fcff;
    text-align: center;
}
.hero-title { font-size:2.7rem; font-weight:900; margin-bottom:14px; text-shadow:0 0 13px #7efaff; }
.hero-subtitle { font-size:1.18em; background:linear-gradient(90deg,#00ffc8,#8f00ff); color:#111;
    padding: 10px 26px; border-radius:21px; font-weight:800; display:inline-block; margin-bottom:16px;
}
.upload-area { background:#1b2130; border-radius:16px; padding:22px; text-align:center;
    box-shadow:0 0 28px #70f3ff55; margin-bottom:28px; }
.search-card { background:linear-gradient(112deg,#161b23 60%,#6148ff44 100%); border-radius:20px; padding:26px 32px;
    box-shadow:0 0 18px #a993ff55; color:#ebebff; margin-bottom:34px; }
.profile-section { background:linear-gradient(110deg,#232256 74%,#1defff77 100%);
    border-radius:18px; box-shadow:0 0 30px #8f00ff44; padding:32px 34px 24px 34px; margin-bottom:30px; margin-top:18px; color:#fff;
    font-size:1.13em; }
.advice-box { background:linear-gradient(90deg,#4527a0 89%,#17e06e 100%);
    border-radius:17px; padding:20px; font-weight:600; margin-top:10px; box-shadow:0 0 16px #00f0ff44;
    border-left:7px solid #17e06e; color:#ffeeee; font-size:1.12em; margin-bottom:24px; }
.status-Dropout { color:#ff365c; font-weight:900; }
.status-Enrolled { color:#17e06e; font-weight:900; }
.status-Graduate { color:#ffe066; font-weight:900; }
.metric { background: #281f52; padding: 16px 24px; border-radius: 16px; font-size: 1.2em; font-weight: 700; color: #00ffc8; margin-bottom:8px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-card">
    <div class="hero-title">🎓 AI Dropout Predictor & Student Counsellor</div>
    <div class="hero-subtitle">RandomForest Model Training & Real-time Prediction</div>
    Upload new student data and search for immediate dropout risk prediction.
</div>
""", unsafe_allow_html=True)

# Paths to save/load models
MODEL_FILE = "rf_dropout_model.joblib"
SCALER_FILE = "scaler.joblib"
LE_FEE_FILE = "le_fee.joblib"
LE_HEALTH_FILE = "le_health.joblib"
LE_STATUS_FILE = "le_status.joblib"
TRAINING_DATA = "synthetic_student_dropout_5000_realistic.csv"

# Step 1: Training the model (run once)
@st.cache_data(show_spinner=False)
def train_and_save_model():
    df = pd.read_csv(TRAINING_DATA)
    df.columns = [c.strip() for c in df.columns]
    le_fee = LabelEncoder()
    df["Fee_Status_enc"] = le_fee.fit_transform(df["Fee_Status"])
    le_health = LabelEncoder()
    df["Health_Issues_enc"] = le_health.fit_transform(df["Health_Issues"])
    df["Status"] = df["Status"].str.strip()
    le_status = LabelEncoder()
    df["Status_enc"] = le_status.fit_transform(df["Status"])
    features = ["Attendance", "Grades_CGPA", "Fee_Status_enc", "No_of_Backs", "Health_Issues_enc"]
    X = df[features]
    y = df["Status_enc"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, stratify=y, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    cr = classification_report(y_val, y_pred, target_names=le_status.classes_)
    joblib.dump(clf, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(le_fee, LE_FEE_FILE)
    joblib.dump(le_health, LE_HEALTH_FILE)
    joblib.dump(le_status, LE_STATUS_FILE)
    return acc, cr

if st.button("Train RandomForest Model (run once)"):
    with st.spinner("Training model..."):
        accuracy, report = train_and_save_model()
        st.success(f"Model trained with accuracy: {accuracy:.4f}")
        st.text_area("Classification Report", report, height=200)

@st.cache_resource(show_spinner=False)
def load_model_and_encoders():
    clf = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    le_fee = joblib.load(LE_FEE_FILE)
    le_health = joblib.load(LE_HEALTH_FILE)
    le_status = joblib.load(LE_STATUS_FILE)
    return clf, scaler, le_fee, le_health, le_status

model_ready = False
try:
    clf, scaler, le_fee, le_health, le_status = load_model_and_encoders()
    model_ready = True
except Exception as e:
    st.warning("Model not trained yet. Click 'Train RandomForest Model' button above to train.")

# Step 3: Upload unlabeled dataset for prediction
uploaded_file = st.file_uploader("Upload unlabeled dataset CSV with Student_ID, Name, Attendance, Grades_CGPA, Fee_Status, No_of_Backs, Health_Issues", type=["csv"])
if uploaded_file is not None and model_ready:
    unlabeled_df = pd.read_csv(uploaded_file)
    required_cols = ['Student_ID','Name','Attendance','Grades_CGPA','Fee_Status','No_of_Backs','Health_Issues']
    missing = [col for col in required_cols if col not in unlabeled_df.columns]
    if missing:
        st.error(f"Missing columns in uploaded dataset: {missing}")
    else:
        unlabeled_df["Fee_Status_enc"] = le_fee.transform(unlabeled_df["Fee_Status"])
        unlabeled_df["Health_Issues_enc"] = le_health.transform(unlabeled_df["Health_Issues"])
        unlabeled_X = scaler.transform(unlabeled_df[["Attendance","Grades_CGPA","Fee_Status_enc","No_of_Backs","Health_Issues_enc"]])
        # Predict status for whole dataset
        unlabeled_df["Predicted_Status_enc"] = clf.predict(unlabeled_X)
        unlabeled_df["Predicted_Status"] = le_status.inverse_transform(unlabeled_df["Predicted_Status_enc"])
        total_students = len(unlabeled_df)
        dropout_count = (unlabeled_df["Predicted_Status"] == "Dropout").sum()
        enrolled_count = (unlabeled_df["Predicted_Status"] == "Enrolled").sum()
        graduate_count = (unlabeled_df["Predicted_Status"] == "Graduate").sum()
        st.success(f"Uploaded {total_students} students for prediction.")
        st.markdown(f"""
            <div style='font-size:1.23em; color:#7efaff; margin-bottom:12px;'>
            <b>Dropout Risk:</b> <span style='color:#ff365c'>{dropout_count}</span><br>
            <b>Likely Enrolled:</b> <span style='color:#17e06e'>{enrolled_count}</span><br>
            <b>Likely Graduate:</b> <span style='color:#ffdd57'>{graduate_count}</span><br>
            <b>Total Students:</b> {total_students}
            </div>
        """, unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 4))
        labels = ['Dropout', 'Enrolled', 'Graduate']
        sizes = [dropout_count, enrolled_count, graduate_count]
        colors = ['#ff365c', '#17e06e', '#ffdd57']
        ax.pie(sizes, labels=[f"{l} ({s})" for l, s in zip(labels, sizes)],
               colors=colors, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 14, 'color': 'black'})
        st.pyplot(fig)
        st.markdown('<div class="search-card"><b>🔍 Search for a Student_ID:</b></div>', unsafe_allow_html=True)
        student_id_input = st.text_input("Enter Student_ID to predict and get counselling (e.g., S0234)")
        if st.button("Predict & Counsel") and student_id_input:
            found = unlabeled_df[unlabeled_df["Student_ID"] == student_id_input]
            if found.empty:
                st.error("Student_ID not found in uploaded dataset.")
            else:
                s = found.iloc[0]
                pred_label = s["Predicted_Status"]
                att, cgpa, fee, backs, health = s["Attendance"], s["Grades_CGPA"], s["Fee_Status_enc"], s["No_of_Backs"], s["Health_Issues_enc"]
                cols = st.columns(5)
                cols[0].metric("Attendance (%)", int(att))
                cols[1].metric("CGPA (0-10)", f"{cgpa:.2f}")
                cols[2].metric("Fee Status", s["Fee_Status"])
                cols[3].metric("No. of Backlogs", int(backs))
                cols[4].metric("Health Issues", s["Health_Issues"])
                st.markdown(f"""
                <div class="profile-section">
                    <h2>Prediction for <span style="color:#7efaff;">{s['Name']} ({student_id_input})</span></h2>
                    <b>Predicted Status:</b> <span class='status-{pred_label}'>{pred_label}</span>
                </div>
                """, unsafe_allow_html=True)
                def counselling_advice(status, attendance, cgpa, fee_enc, backs, health_enc):
                    advice = f"<div class='advice-box'><b>🧑‍💼 Counselling Advice:</b><br>"
                    if status == "Dropout":
                        advice += "⚠ <b>High dropout risk detected.</b><br>"
                        if attendance < 50:
                            advice += "• Improve attendance.<br>"
                        if cgpa < 5:
                            advice += "• Focus on academic performance.<br>"
                        if fee_enc == le_fee.transform(['Due'])[0]:
                            advice += "• Pay pending fees.<br>"
                        if backs > 2:
                            advice += "• Clear backlogs soon.<br>"
                        if health_enc == le_health.transform(['Yes'])[0]:
                            advice += "• Seek medical or mental health support.<br>"
                    elif status == "Enrolled":
                        advice += "✅ Student likely to continue studies.<br>"
                        if attendance < 75:
                            advice += "• Attendance could improve.<br>"
                        if cgpa < 7:
                            advice += "• Work on raising CGPA.<br>"
                        if backs > 0:
                            advice += "• Clear backlogs.<br>"
                    elif status == "Graduate":
                        advice += "🎓 On track for graduation!<br>"
                        advice += "• Consider internships & career counseling.<br>"
                    advice += "</div>"
                    return advice
                st.markdown(counselling_advice(pred_label, att, cgpa, fee, backs, health), unsafe_allow_html=True)
