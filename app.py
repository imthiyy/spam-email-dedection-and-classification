import streamlit as st
import pickle
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="SOC Email Security Center",
    page_icon="🛡",
    layout="wide"
)

# -----------------------------
# Animated Corporate Background
# -----------------------------
st.markdown("""
<style>

/* Animated Gradient Background */
.stApp {
    background: linear-gradient(-45deg, #0f172a, #1e293b, #0f172a, #1e293b);
    background-size: 400% 400%;
    animation: gradientMove 15s ease infinite;
    color: white;
}

/* Animation */
@keyframes gradientMove {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Glass Metric Cards */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border-radius: 12px;
    padding: 15px;
    border: 1px solid rgba(255,255,255,0.1);
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: 600;
    border: none;
    transition: 0.3s ease;
}

.stButton>button:hover {
    transform: scale(1.05);
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
with open("spam_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("vectorizer.pkl", "rb") as vec_file:
    vectorizer = pickle.load(vec_file)

# -----------------------------
# Clean Function
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# -----------------------------
# Session State
# -----------------------------
if "total" not in st.session_state:
    st.session_state.total = 0
    st.session_state.spam = 0
    st.session_state.ham = 0
    st.session_state.logs = []

# -----------------------------
# Header
# -----------------------------
st.title("🛡 Security Operations Center (SOC)")
st.caption("Real-Time AI Email Threat Monitoring System")

st.markdown("---")

# -----------------------------
# Performance Metrics
# -----------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model Accuracy", "97%")
col2.metric("Spam Precision", "94%")
col3.metric("Spam Recall", "92%")
col4.metric("System Status", "Active")

st.markdown("---")

# -----------------------------
# Mode Selection
# -----------------------------
option = st.radio("Detection Mode", ["Single Email Scan", "Bulk Threat Analysis"])

# ====================================================
# SINGLE EMAIL SCAN
# ====================================================
if option == "Single Email Scan":

    user_input = st.text_area("Enter Email Content:")

    if st.button("Run Security Scan"):

        if user_input.strip() == "":
            st.warning("Please enter a message.")
        else:
            cleaned = clean_text(user_input)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)
            probability = model.predict_proba(vectorized)

            spam_prob = probability[0][1] * 100
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            st.session_state.total += 1

            if spam_prob < 40:
                severity = "Low"
            elif spam_prob < 70:
                severity = "Medium"
            elif spam_prob < 90:
                severity = "High"
            else:
                severity = "Critical"

            if prediction[0] == 1:
                st.session_state.spam += 1
                st.error(f"🚨 Threat Detected | Risk: {spam_prob:.2f}% | Severity: {severity}")
            else:
                st.session_state.ham += 1
                severity = "Safe"
                st.success(f"✅ Email Safe | Confidence: {100 - spam_prob:.2f}%")

            st.session_state.logs.append({
                "Timestamp": timestamp,
                "Risk Score": f"{spam_prob:.2f}%",
                "Severity": severity
            })

            # Risk Gauge
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=spam_prob,
                title={'text': "Threat Risk Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#ef4444"},
                    'steps': [
                        {'range': [0, 40], 'color': "#16a34a"},
                        {'range': [40, 70], 'color': "#f59e0b"},
                        {'range': [70, 100], 'color': "#dc2626"}
                    ]
                }
            ))

            st.plotly_chart(gauge, width="stretch")

# ====================================================
# BULK THREAT ANALYSIS
# ====================================================
if option == "Bulk Threat Analysis":

    uploaded_file = st.file_uploader("Upload CSV (must contain 'message' column)", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if "message" not in df.columns:
            st.error("CSV must contain 'message' column.")
        else:
            df["cleaned"] = df["message"].apply(clean_text)
            vectorized = vectorizer.transform(df["cleaned"])
            predictions = model.predict(vectorized)

            spam_count = sum(predictions)
            ham_count = len(predictions) - spam_count

            st.session_state.total += len(predictions)
            st.session_state.spam += spam_count
            st.session_state.ham += ham_count

            st.dataframe(df, width="stretch")

# -----------------------------
# Live Dashboard
# -----------------------------
st.markdown("---")
st.subheader("📊 Live Threat Dashboard")

col1, col2, col3 = st.columns(3)
col1.metric("Total Scanned", st.session_state.total)
col2.metric("Threats Detected", st.session_state.spam)
col3.metric("Safe Emails", st.session_state.ham)

if st.session_state.total > 0:
    pie_df = pd.DataFrame({
        "Category": ["Threats", "Safe"],
        "Count": [st.session_state.spam, st.session_state.ham]
    })

    fig = px.pie(pie_df, names="Category", values="Count", title="Threat Distribution")
    st.plotly_chart(fig, width="stretch")

# -----------------------------
# Threat Log
# -----------------------------
st.markdown("---")
st.subheader("🕒 Threat Activity Log")

if st.session_state.logs:
    log_df = pd.DataFrame(st.session_state.logs[::-1])
    st.dataframe(log_df, width="stretch")
else:
    st.info("No threat activity recorded yet.")

st.markdown("---")
st.markdown('<div class="footer">Enterprise SOC AI | Logistic Regression + TF-IDF</div>', unsafe_allow_html=True)