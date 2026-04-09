# =============================================================
#   LoanSense — Loan Approval Prediction System
#   Model   : Logistic Regression (scikit-learn)
#   UI      : Streamlit
#   Dataset : Auto-generated synthetic data (5 000 rows)
#
#   HOW TO RUN
#   ----------
#   Step 1 : pip install streamlit scikit-learn pandas numpy joblib
#   Step 2 : streamlit run loan_approval_app.py
# =============================================================

import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────────────────────
# SECTION 1 — CONSTANTS
# ─────────────────────────────────────────────────────────────

EMP_MAP = {
    "salaried":       2,
    "business_owner": 1,
    "self_employed":  0,
    "unemployed":    -5,
}

DATASET_PATH = "loan_data.csv"
MODEL_PATH   = "loan_model.pkl"
SCALER_PATH  = "loan_scaler.pkl"


# ─────────────────────────────────────────────────────────────
# SECTION 2 — DATASET GENERATION (5 000 synthetic rows)
# ─────────────────────────────────────────────────────────────

def generate_dataset(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    credit_score  = rng.integers(300, 851, n)
    annual_income = rng.integers(150_000, 5_000_001, n)
    loan_amount   = rng.integers(50_000,  8_000_001, n)
    monthly_debt  = rng.integers(0, 100_001, n)
    employment    = rng.choice(
        list(EMP_MAP.keys()), n, p=[0.55, 0.15, 0.25, 0.05]
    )
    loan_term = rng.choice([1, 3, 5, 10, 20], n)

    monthly_income = annual_income / 12
    dti = monthly_debt / (monthly_income + 1e-9)
    lti = loan_amount  / (annual_income   + 1e-9)
    emp_score = np.array([EMP_MAP[e] for e in employment])

    score = (
        np.where(credit_score >= 800,  3,
        np.where(credit_score >= 740,  2,
        np.where(credit_score >= 670,  1,
        np.where(credit_score >= 580, -1, -3))))
        + np.where(dti < 0.20,  3,
          np.where(dti < 0.35,  1,
          np.where(dti < 0.43, -1, -3)))
        + np.where(lti < 2,  2,
          np.where(lti < 4,  0,
          np.where(lti < 6, -2, -3)))
        + emp_score
        + np.where(loan_term <= 3,  1,
          np.where(loan_term <= 7,  0, -1))
    )

    noise    = rng.normal(0, 1.2, n)
    approved = ((score + noise) >= 2).astype(int)

    return pd.DataFrame({
        "credit_score":  credit_score,
        "annual_income": annual_income,
        "loan_amount":   loan_amount,
        "monthly_debt":  monthly_debt,
        "dti":           dti.round(4),
        "lti":           lti.round(4),
        "employment":    employment,
        "loan_term":     loan_term,
        "approved":      approved,
    })


# ─────────────────────────────────────────────────────────────
# SECTION 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "credit_score": df["credit_score"],
        "dti":          df["dti"],
        "lti":          df["lti"],
        "employment":   df["employment"].map(EMP_MAP).fillna(0),
        "loan_term":    df["loan_term"],
    })


# ─────────────────────────────────────────────────────────────
# SECTION 4 — TRAIN / LOAD MODEL
# ─────────────────────────────────────────────────────────────

def train_and_save():
    df = generate_dataset()
    df.to_csv(DATASET_PATH, index=False)

    X = build_features(df)
    y = df["approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler  = StandardScaler()
    X_tr    = scaler.fit_transform(X_train)
    X_te    = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_tr, y_train)
    acc = accuracy_score(y_test, model.predict(X_te))

    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    return model, scaler, acc


@st.cache_resource(show_spinner="Training model — first run only...")
def load_or_train():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH), None
    return train_and_save()


# ─────────────────────────────────────────────────────────────
# SECTION 5 — FACTOR EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate_factors(credit, dti, lti, employment, term):
    factors = []

    if   credit >= 800: factors.append(("Credit score",        f"{credit} — Exceptional", "✅"))
    elif credit >= 740: factors.append(("Credit score",        f"{credit} — Very good",   "✅"))
    elif credit >= 670: factors.append(("Credit score",        f"{credit} — Good",        "✅"))
    elif credit >= 580: factors.append(("Credit score",        f"{credit} — Fair",        "⚠️"))
    else:               factors.append(("Credit score",        f"{credit} — Poor",        "🔴"))

    pct = f"{dti*100:.1f}%"
    if   dti < 0.20: factors.append(("Debt-to-income ratio", f"{pct} — Excellent",  "✅"))
    elif dti < 0.35: factors.append(("Debt-to-income ratio", f"{pct} — Manageable", "✅"))
    elif dti < 0.43: factors.append(("Debt-to-income ratio", f"{pct} — High",       "⚠️"))
    else:            factors.append(("Debt-to-income ratio", f"{pct} — Critical",   "🔴"))

    lx = f"{lti:.2f}x"
    if   lti < 2: factors.append(("Loan-to-income ratio", f"{lx} — Low risk",  "✅"))
    elif lti < 4: factors.append(("Loan-to-income ratio", f"{lx} — Moderate",  "⚠️"))
    elif lti < 6: factors.append(("Loan-to-income ratio", f"{lx} — High",      "⚠️"))
    else:         factors.append(("Loan-to-income ratio", f"{lx} — Very high", "🔴"))

    emp_display = {
        "salaried":       ("Salaried — Stable income",        "✅"),
        "business_owner": ("Business owner — Owner verified",  "✅"),
        "self_employed":  ("Self-employed — Variable income",  "⚠️"),
        "unemployed":     ("Unemployed — No income",           "🔴"),
    }
    lbl, icon = emp_display.get(employment, ("Unknown", "⚠️"))
    factors.append(("Employment", lbl, icon))

    if   term <= 3: factors.append(("Loan term", f"{term} yr — Short term",  "✅"))
    elif term <= 7: factors.append(("Loan term", f"{term} yr — Medium term", "⚠️"))
    else:           factors.append(("Loan term", f"{term} yr — Long term",   "⚠️"))

    return factors


# ─────────────────────────────────────────────────────────────
# SECTION 6 — STREAMLIT UI
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LoanSense — Loan Approval",
    page_icon="🏦",
    layout="centered",
)

st.markdown("""
<style>
    .block-container { max-width: 740px; padding-top: 2rem; }

    .stButton > button {
        width: 100%; height: 3rem;
        background: #0f1c2e; color: #ffffff;
        border: none; border-radius: 10px;
        font-size: 1rem; font-weight: 500;
        letter-spacing: 0.02em;
        transition: background 0.2s;
    }
    .stButton > button:hover { background: #1a2d45; }

    /* Factor rows: dark card, always readable */
    .factor-row {
        display: flex; align-items: center; gap: 12px;
        padding: 11px 16px; border-radius: 8px;
        background: #1e2d40; border: 1px solid #2e4060;
        margin-bottom: 8px; font-size: 14px;
        color: #e8eef5 !important;
    }
    .factor-row strong { color: #ffffff !important; }
    .factor-row span   { color: #e8eef5 !important; }
    .f-icon { font-size: 18px; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("## 🏦 LoanSense")
st.markdown("### Loan Approval Prediction System")
st.markdown(
    "Enter the applicant's financial details. "
    "The Logistic Regression model evaluates 5 risk factors and returns an instant decision."
)
st.divider()

# Load model
model, scaler, train_acc = load_or_train()
if train_acc is not None:
    st.success(f"✅ Model trained — test accuracy: **{train_acc:.2%}**")

# Input form
with st.form("loan_form"):
    st.subheader("📋 Applicant Info")
    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Full name", placeholder="e.g. Rahul Sharma")
    with c2:
        employment = st.selectbox(
            "Employment status",
            options=["salaried", "self_employed", "business_owner", "unemployed"],
            format_func=lambda x: {
                "salaried":       "Salaried",
                "self_employed":  "Self-employed",
                "business_owner": "Business owner",
                "unemployed":     "Unemployed",
            }[x],
        )

    st.subheader("💰 Financial Details")
    c3, c4 = st.columns(2)
    with c3:
        annual_income = st.number_input("Annual income (₹)",         min_value=0, value=800_000,   step=10_000)
        credit_score  = st.number_input("Credit score (300 – 850)",  min_value=300, max_value=850, value=700)
        loan_term     = st.selectbox("Loan term (years)", [1, 3, 5, 10, 20], index=2)
    with c4:
        loan_amount   = st.number_input("Loan amount requested (₹)", min_value=0, value=1_500_000, step=10_000)
        monthly_debt  = st.number_input("Existing monthly debt (₹)", min_value=0, value=0,          step=1_000)
        _purpose      = st.selectbox("Loan purpose",
                                     ["Home purchase", "Education", "Vehicle", "Business", "Personal"])

    submitted = st.form_submit_button("🔍  Evaluate Application")

# Results
if submitted:
    if annual_income == 0:
        st.error("⚠️ Please enter a valid annual income."); st.stop()
    if loan_amount == 0:
        st.error("⚠️ Please enter a valid loan amount."); st.stop()

    applicant      = name.strip() or "Applicant"
    monthly_income = annual_income / 12
    dti = monthly_debt / (monthly_income + 1e-9)
    lti = loan_amount  / (annual_income  + 1e-9)

    X_input = pd.DataFrame([{
        "credit_score": credit_score,
        "dti":          dti,
        "lti":          lti,
        "employment":   EMP_MAP.get(employment, 0),
        "loan_term":    loan_term,
    }])

    X_scaled    = scaler.transform(X_input)
    prediction  = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0]
    confidence  = probability[prediction] * 100
    approved    = bool(prediction == 1)

    st.divider()

    # Verdict
    if approved:
        st.success("## ✅  Approved")
        st.markdown(f"**{applicant}'s** application meets the lending criteria.")
    else:
        st.error("## ❌  Not Approved")
        st.markdown(f"**{applicant}'s** application does not meet the lending criteria.")

    st.markdown(f"**Model confidence:** {confidence:.1f}%")
    st.progress(confidence / 100)

    # Metrics
    st.divider()
    st.subheader("📊 Key Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Credit score",   credit_score)
    m2.metric("Debt-to-income", f"{dti*100:.1f}%")
    m3.metric("Loan-to-income", f"{lti:.2f}x")
    m4.metric("Monthly income", f"₹{monthly_income:,.0f}")

    # Factor breakdown
    st.subheader("🔍 Factor Breakdown")
    for label, detail, icon in evaluate_factors(credit_score, dti, lti, employment, loan_term):
        st.markdown(
            f'<div class="factor-row">'
            f'<span class="f-icon">{icon}</span>'
            f'<span><strong>{label}</strong> &nbsp;—&nbsp; {detail}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Suggestions
    st.divider()
    st.subheader("💡 Suggestions")
    tips = []
    if credit_score < 670:
        tips.append("Improve your credit score — pay bills on time and reduce outstanding balances.")
    if dti > 0.35:
        tips.append("Reduce monthly debt before applying. Target a DTI below 35%.")
    if lti > 4:
        tips.append("Consider requesting a smaller loan relative to your annual income.")
    if employment == "unemployed":
        tips.append("Secure stable employment before reapplying.")
    if not tips:
        tips.append("The application looks strong. Maintain your current financial profile.")
    for tip in tips:
        st.info(f"→ {tip}")

    # Model internals
    with st.expander("🛠  Model internals (for learning)"):
        st.markdown("**Features sent to the model:**")
        disp = X_input.rename(columns={
            "credit_score": "Credit Score",
            "dti":          "Debt-to-Income",
            "lti":          "Loan-to-Income",
            "employment":   "Employment (encoded)",
            "loan_term":    "Loan Term (yrs)",
        })
        st.dataframe(disp, use_container_width=True, hide_index=True)

        st.markdown("**Class probabilities:**")
        st.dataframe(
            pd.DataFrame({
                "Outcome":     ["Rejected", "Approved"],
                "Probability": [f"{probability[0]*100:.1f}%",
                                f"{probability[1]*100:.1f}%"],
            }),
            use_container_width=True, hide_index=True,
        )

        st.markdown("**Logistic Regression coefficients** *(higher = stronger positive impact)*:")
        coef_df = pd.DataFrame({
            "Feature":     ["Credit Score", "Debt-to-Income", "Loan-to-Income",
                            "Employment",   "Loan Term"],
            "Coefficient": model.coef_[0].round(4),
        }).sort_values("Coefficient", ascending=False)
        st.dataframe(coef_df, use_container_width=True, hide_index=True)

        if os.path.exists(DATASET_PATH):
            st.markdown(f"**Training data** (`{DATASET_PATH}`) — first 5 rows:")
            st.dataframe(pd.read_csv(DATASET_PATH).head(5),
                         use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "⚠️ Educational ML demo using Logistic Regression on synthetic data. "
    "Not intended for real financial or lending decisions."
)