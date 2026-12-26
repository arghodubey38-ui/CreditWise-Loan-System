from pathlib import Path
import html
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths & Page Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_approval_data.csv"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

OHE_COLS = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
]

st.set_page_config(
    page_title="Credit Wise · Loan Approval Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom Dark Fintech Styling (inspired by the Credit Wise design preview)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Global canvas */
    .stApp {
        background: radial-gradient(circle at 18% 0%, #0d1512 0%, #05070a 45%, #000000 100%);
        color: #f3f4f6;
    }

    /* Hide default Streamlit chrome clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background: transparent !important;}

    .block-container {
        max-width: 980px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Main Credit Wise brand header card */
    .cw-hero {
        background: #080b0f;
        border: 1px solid #232832;
        border-radius: 16px;
        padding: 1.5rem 1.75rem 1.35rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }
    .cw-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
    }
    .cw-brand {
        font-size: 0.92rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #f9fafb;
        text-transform: uppercase;
    }
    .cw-badge {
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.28);
        padding: 0.24rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .cw-title {
        font-size: 2.05rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .cw-subtitle {
        font-size: 0.98rem;
        color: #9ca3af;
        margin: 0;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: #0b0f14;
        border: 1px solid #1f252f;
        border-radius: 12px;
        padding: 0.32rem;
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #9ca3af;
        font-weight: 600;
        font-size: 0.9rem;
        padding: 0.45rem 1rem;
        border: none;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(16, 185, 129, 0.14) !important;
        color: #34d399 !important;
        border: 1px solid rgba(52, 211, 153, 0.28) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Input card container styling */
    .cw-section-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6b7280;
        margin-bottom: 0.65rem;
    }

    /* Clean Streamlit form container */
    [data-testid="stForm"] {
        background: #080b0f;
        border: 1px solid #232832;
        border-radius: 16px;
        padding: 1.5rem 1.75rem 1.65rem 1.75rem;
    }

    /* Form labels */
    label[data-testid="stWidgetLabel"] p {
        color: #e5e7eb !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }

    /* Number & Select inputs */
    div[data-baseweb="input"], div[data-baseweb="select"] > div {
        background-color: #11161d !important;
        border-color: #28303d !important;
        border-radius: 10px !important;
        color: #f9fafb !important;
    }
    div[data-baseweb="input"] input {
        color: #f9fafb !important;
        font-size: 1rem !important;
        font-weight: 500 !important;
    }

    /* Expander inside form */
    details[data-testid="stExpander"] {
        background: #0c1016;
        border: 1px solid #232832;
        border-radius: 12px;
        margin-top: 0.6rem;
        margin-bottom: 0.9rem;
    }
    details[data-testid="stExpander"] summary {
        color: #d1d5db;
        font-weight: 600;
    }

    /* Primary submit button */
    div[data-testid="stFormSubmitButton"] > button {
        width: 100%;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: #03150e;
        font-weight: 700;
        font-size: 0.98rem;
        border: none;
        border-radius: 10px;
        padding: 0.72rem 1.2rem;
        margin-top: 0.4rem;
        transition: all 0.2s ease;
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(135deg, #34d399 0%, #10b981 100%);
        color: #02120c;
        box-shadow: 0 0 20px rgba(16, 185, 129, 0.28);
    }

    /* Prediction result boxes */
    .cw-pred-box {
        border-radius: 14px;
        padding: 1.75rem 1.5rem;
        text-align: center;
        margin-top: 1.15rem;
    }
    .cw-pred-idle {
        background: #23262c;
        border: 1px solid #3f4652;
    }
    .cw-pred-approved {
        background: linear-gradient(180deg, rgba(16, 185, 129, 0.14) 0%, rgba(8, 22, 17, 0.92) 100%);
        border: 1px solid rgba(52, 211, 153, 0.55);
    }
    .cw-pred-rejected {
        background: linear-gradient(180deg, rgba(239, 68, 68, 0.14) 0%, rgba(24, 10, 12, 0.92) 100%);
        border: 1px solid rgba(248, 113, 113, 0.55);
    }
    .cw-icon-ring {
        width: 40px;
        height: 40px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.7rem;
    }
    .cw-ring-green {
        border: 2px solid #22c55e;
        color: #22c55e;
        background: rgba(34, 197, 94, 0.12);
    }
    .cw-ring-red {
        border: 2px solid #ef4444;
        color: #f87171;
        background: rgba(239, 68, 68, 0.12);
    }
    .cw-pred-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.25rem 0;
    }
    .cw-pred-sub {
        font-size: 0.92rem;
        color: #9ca3af;
        margin: 0;
    }
    .cw-prob-pill-row {
        display: flex;
        justify-content: center;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-top: 1.15rem;
    }
    .cw-mini-stat {
        background: rgba(0, 0, 0, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 0.6rem 1.05rem;
        min-width: 150px;
    }
    .cw-mini-label {
        font-size: 0.72rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .cw-mini-value {
        font-size: 1.18rem;
        font-weight: 700;
        color: #f9fafb;
        margin-top: 0.15rem;
    }

    /* Factor chips */
    .cw-factors {
        background: #080b0f;
        border: 1px solid #232832;
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-top: 1rem;
    }
    .cw-factor-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.45rem 0;
        border-bottom: 1px solid #181c24;
        font-size: 0.9rem;
    }
    .cw-factor-item:last-child {
        border-bottom: none;
    }
    .cw-tag-good { color: #34d399; font-weight: 600; }
    .cw-tag-warn { color: #fbbf24; font-weight: 600; }
    .cw-tag-bad  { color: #f87171; font-weight: 600; }

    /* KPI cards for Analytics tab */
    .cw-kpi {
        background: #080b0f;
        border: 1px solid #232832;
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
    }
    .cw-kpi-label {
        font-size: 0.78rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .cw-kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 0.2rem;
    }
    .cw-kpi-note {
        font-size: 0.78rem;
        color: #34d399;
        margin-top: 0.15rem;
    }

    /* Footer note */
    .cw-footnote {
        font-size: 0.8rem;
        color: #6b7280;
        margin-top: 0.85rem;
        text-align: left;
    }

    /* Quick-preset strip */
    .cw-card-panel {
        background: #080b0f;
        border: 1px solid #232832;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data, Model & Preprocessing Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


@st.cache_data
def get_cleaned_defaults_and_options():
    raw = load_raw_data()
    df = raw.copy()
    cat_cols = df.select_dtypes(include=["object"]).columns
    num_cols = df.select_dtypes(include=["number"]).columns
    df[num_cols] = SimpleImputer(strategy="mean").fit_transform(df[num_cols])
    df[cat_cols] = SimpleImputer(strategy="most_frequent").fit_transform(df[cat_cols])

    options = {c: sorted(raw[c].dropna().unique().tolist()) for c in OHE_COLS + ["Education_Level"]}
    medians = {c: float(raw[c].median()) for c in num_cols if c != "Applicant_ID"}
    modes = {c: str(raw[c].mode().iloc[0]) for c in OHE_COLS + ["Education_Level"]}
    return df, options, medians, modes


@st.cache_data
def compute_model_benchmarks():
    df, _, _, _ = get_cleaned_defaults_and_options()
    proc = df.drop("Applicant_ID", axis=1).copy()

    le_edu = LabelEncoder()
    proc["Education_Level"] = le_edu.fit_transform(proc["Education_Level"])
    le_target = LabelEncoder()
    proc["Loan_Approved"] = le_target.fit_transform(proc["Loan_Approved"])

    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoded = ohe.fit_transform(proc[OHE_COLS])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(OHE_COLS), index=proc.index)
    proc = pd.concat([proc.drop(columns=OHE_COLS), encoded_df], axis=1)

    proc["DTI_Ratio_sq"] = proc["DTI_Ratio"] ** 2
    proc["Credit_Score_sq"] = proc["Credit_Score"] ** 2

    X = proc.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"])
    y = proc["Loan_Approved"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Naive Bayes": GaussianNB(),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    }

    rows = []
    cms = {}
    for name, clf in candidates.items():
        clf.fit(X_train_s, y_train)
        pred = clf.predict(X_test_s)
        prob = clf.predict_proba(X_test_s)[:, 1]
        rows.append(
            {
                "Model": name,
                "Precision": precision_score(y_test, pred),
                "Recall": recall_score(y_test, pred),
                "F1 Score": f1_score(y_test, pred),
                "Accuracy": accuracy_score(y_test, pred),
                "ROC-AUC": roc_auc_score(y_test, prob),
            }
        )
        cms[name] = confusion_matrix(y_test, pred)

    corr = proc.corr()["Loan_Approved"].drop("Loan_Approved").sort_values()
    return pd.DataFrame(rows), cms, corr


def build_feature_vector(inputs: dict, feature_names: list[str]) -> pd.DataFrame:
    """Construct the exact 27-feature vector matching credit_wise.ipynb Cell 36."""
    row = pd.Series(0.0, index=feature_names, dtype=float)

    row["Applicant_Income"] = float(inputs["Applicant_Income"])
    row["Coapplicant_Income"] = float(inputs["Coapplicant_Income"])
    row["Age"] = float(inputs["Age"])
    row["Dependents"] = float(inputs["Dependents"])
    row["Existing_Loans"] = float(inputs["Existing_Loans"])
    row["Savings"] = float(inputs["Savings"])
    row["Collateral_Value"] = float(inputs["Collateral_Value"])
    row["Loan_Amount"] = float(inputs["Loan_Amount"])
    row["Loan_Term"] = float(inputs["Loan_Term"])

    # LabelEncoder alphabetical mapping: Graduate -> 0, Not Graduate -> 1
    row["Education_Level"] = 0.0 if inputs["Education_Level"] == "Graduate" else 1.0

    # Feature engineering from credit_wise.ipynb
    row["DTI_Ratio_sq"] = float(inputs["DTI_Ratio"]) ** 2
    row["Credit_Score_sq"] = float(inputs["Credit_Score"]) ** 2

    # OneHotEncoder(drop="first") maps baseline category to all 0s
    for col in OHE_COLS:
        dummy_col = f"{col}_{inputs[col]}"
        if dummy_col in row.index:
            row[dummy_col] = 1.0

    return pd.DataFrame([row], columns=feature_names)


def evaluate_factors(inputs: dict) -> list[tuple[str, str, str]]:
    """Return human-readable (label, status_text, css_class) decision factors."""
    factors = []
    cs = inputs["Credit_Score"]
    if cs >= 720:
        factors.append(("Credit Score", f"{int(cs)} · Strong", "cw-tag-good"))
    elif cs >= 650:
        factors.append(("Credit Score", f"{int(cs)} · Fair", "cw-tag-warn"))
    else:
        factors.append(("Credit Score", f"{int(cs)} · Needs improvement", "cw-tag-bad"))

    dti = inputs["DTI_Ratio"]
    if dti <= 0.30:
        factors.append(("Debt-to-Income Ratio", f"{dti:.2f} · Healthy", "cw-tag-good"))
    elif dti <= 0.42:
        factors.append(("Debt-to-Income Ratio", f"{dti:.2f} · Moderate", "cw-tag-warn"))
    else:
        factors.append(("Debt-to-Income Ratio", f"{dti:.2f} · High risk", "cw-tag-bad"))

    total_income = inputs["Applicant_Income"] + inputs["Coapplicant_Income"]
    lti = inputs["Loan_Amount"] / total_income if total_income > 0 else 99.0
    if lti <= 2.0:
        factors.append(("Loan-to-Income Multiple", f"{lti:.2f}× · Comfortable", "cw-tag-good"))
    elif lti <= 3.5:
        factors.append(("Loan-to-Income Multiple", f"{lti:.2f}× · Elevated", "cw-tag-warn"))
    else:
        factors.append(("Loan-to-Income Multiple", f"{lti:.2f}× · Stretched", "cw-tag-bad"))

    cov = inputs["Collateral_Value"] / inputs["Loan_Amount"] if inputs["Loan_Amount"] > 0 else 0.0
    if cov >= 1.2:
        factors.append(("Collateral Coverage", f"{cov:.2f}× · Well secured", "cw-tag-good"))
    elif cov >= 0.7:
        factors.append(("Collateral Coverage", f"{cov:.2f}× · Partial", "cw-tag-warn"))
    else:
        factors.append(("Collateral Coverage", f"{cov:.2f}× · Low coverage", "cw-tag-bad"))

    return factors


def plotly_dark_layout(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e5e7eb"), x=0.02),
        paper_bgcolor="#080b0f",
        plot_bgcolor="#080b0f",
        font=dict(color="#9ca3af", size=12),
        height=height,
        margin=dict(l=20, r=20, t=46, b=28),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#d1d5db")),
    )
    fig.update_xaxes(gridcolor="#1a202c", zerolinecolor="#232832")
    fig.update_yaxes(gridcolor="#1a202c", zerolinecolor="#232832")
    return fig


# ---------------------------------------------------------------------------
# Load Assets
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(f"Dataset not found at `{DATA_PATH}`.")
    st.stop()

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error(
        "Trained model artifacts are missing. Expected `models/model.pkl` and `models/scaler.pkl`."
    )
    st.stop()

raw_df = load_raw_data()
clean_df, cat_options, num_medians, cat_modes = get_cleaned_defaults_and_options()
model, scaler = load_artifacts()
feature_names = list(scaler.feature_names_in_)
model_display_name = type(model).__name__

# ---------------------------------------------------------------------------
# Hero Header (mirrors the Credit Wise interface preview)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="cw-hero">
        <div class="cw-topbar">
            <span class="cw-brand">Credit Wise</span>
            <span class="cw-badge">ML Application</span>
        </div>
        <h1 class="cw-title">Loan Approval Predictor</h1>
        <p class="cw-subtitle">Enter applicant details to estimate loan approval.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_analytics, tab_data = st.tabs(
    ["Predictor", "Analytics & Model Insights", "Data Explorer"]
)

# ===========================================================================
# TAB 1: LOAN APPROVAL PREDICTOR
# ===========================================================================
with tab_predict:
    emp_opts = cat_options["Employment_Status"]
    purpose_opts = cat_options["Loan_Purpose"]
    marital_opts = cat_options["Marital_Status"]
    prop_opts = cat_options["Property_Area"]
    edu_opts = cat_options["Education_Level"]
    gender_opts = cat_options["Gender"]
    employer_opts = cat_options["Employer_Category"]

    with st.form("credit_wise_form"):
        st.markdown('<div class="cw-section-label">Primary Applicant Details</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="large")
        with col1:
            applicant_income = st.number_input(
                "Applicant income (₹)",
                min_value=0,
                max_value=1_000_000,
                value=50_000,
                step=1_000,
                help="Monthly income of primary applicant. Training dataset range: ₹2,009 – ₹19,988.",
            )
            employment_status = st.selectbox(
                "Employment status",
                options=emp_opts,
                index=emp_opts.index("Salaried") if "Salaried" in emp_opts else 0,
            )
        with col2:
            credit_score = st.number_input(
                "Credit score",
                min_value=300,
                max_value=900,
                value=750,
                step=5,
                help="Applicant credit score. Training dataset range: 550 – 799.",
            )
            loan_purpose = st.selectbox(
                "Loan purpose",
                options=purpose_opts,
                index=purpose_opts.index("Home") if "Home" in purpose_opts else 0,
            )

        with st.expander("Additional financial & profile details (pre-filled with dataset medians)", expanded=False):
            st.caption(
                "All 18 applicant fields are passed to the trained model. Defaults reflect dataset medians and modes."
            )
            f1, f2, f3 = st.columns(3, gap="medium")
            with f1:
                coapplicant_income = st.number_input(
                    "Coapplicant income (₹)",
                    min_value=0,
                    max_value=500_000,
                    value=int(round(num_medians["Coapplicant_Income"])),
                    step=500,
                )
                dti_ratio = st.slider(
                    "DTI ratio (Debt-to-Income)",
                    min_value=0.05,
                    max_value=0.80,
                    value=0.25,
                    step=0.01,
                    help="Monthly debt payments divided by monthly income. Lower is better.",
                )
                existing_loans = st.selectbox(
                    "Existing loans",
                    options=[0, 1, 2, 3, 4, 5],
                    index=int(min(max(round(num_medians["Existing_Loans"]), 0), 5)),
                )
            with f2:
                loan_amount = st.number_input(
                    "Loan amount (₹)",
                    min_value=500,
                    max_value=1_000_000,
                    value=int(round(num_medians["Loan_Amount"])),
                    step=500,
                )
                loan_term = st.selectbox(
                    "Loan term (months)",
                    options=[12, 24, 36, 48, 60, 72, 84],
                    index=3,
                )
                savings = st.number_input(
                    "Savings (₹)",
                    min_value=0,
                    max_value=1_000_000,
                    value=int(round(num_medians["Savings"])),
                    step=500,
                )
            with f3:
                collateral_value = st.number_input(
                    "Collateral value (₹)",
                    min_value=0,
                    max_value=2_000_000,
                    value=int(round(num_medians["Collateral_Value"])),
                    step=1_000,
                )
                age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=75,
                    value=int(round(num_medians["Age"])),
                    step=1,
                )
                dependents = st.selectbox(
                    "Dependents",
                    options=[0, 1, 2, 3, 4, 5],
                    index=int(min(max(round(num_medians["Dependents"]), 0), 5)),
                )

            p1, p2, p3, p4 = st.columns(4, gap="medium")
            with p1:
                marital_status = st.selectbox(
                    "Marital status",
                    options=marital_opts,
                    index=marital_opts.index(cat_modes["Marital_Status"]),
                )
            with p2:
                education_level = st.selectbox(
                    "Education level",
                    options=edu_opts,
                    index=edu_opts.index(cat_modes["Education_Level"]),
                )
            with p3:
                property_area = st.selectbox(
                    "Property area",
                    options=prop_opts,
                    index=prop_opts.index(cat_modes["Property_Area"]),
                )
            with p4:
                employer_category = st.selectbox(
                    "Employer category",
                    options=employer_opts,
                    index=employer_opts.index(cat_modes["Employer_Category"]),
                )
            gender = st.selectbox(
                "Gender",
                options=gender_opts,
                index=gender_opts.index(cat_modes["Gender"]),
            )

        submitted = st.form_submit_button("Predict Loan Approval")

    if submitted:
        user_inputs = {
            "Applicant_Income": applicant_income,
            "Coapplicant_Income": coapplicant_income,
            "Employment_Status": employment_status,
            "Age": age,
            "Marital_Status": marital_status,
            "Dependents": dependents,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "DTI_Ratio": dti_ratio,
            "Savings": savings,
            "Collateral_Value": collateral_value,
            "Loan_Amount": loan_amount,
            "Loan_Term": loan_term,
            "Loan_Purpose": loan_purpose,
            "Property_Area": property_area,
            "Education_Level": education_level,
            "Gender": gender,
            "Employer_Category": employer_category,
        }

        features_df = build_feature_vector(user_inputs, feature_names)
        features_scaled = scaler.transform(features_df)
        pred = int(model.predict(features_scaled)[0])
        proba = model.predict_proba(features_scaled)[0]
        approval_prob = float(proba[1]) * 100.0
        confidence = float(max(proba)) * 100.0

        st.session_state["cw_last_result"] = {
            "pred": pred,
            "approval_prob": approval_prob,
            "confidence": confidence,
            "inputs": user_inputs,
        }

    # Prediction card (matches preview idle box before submit, rich live card after)
    result = st.session_state.get("cw_last_result")
    if result is None:
        st.markdown(
            """
            <div class="cw-pred-box cw-pred-idle">
                <div class="cw-icon-ring cw-ring-green"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg></div>
                <p class="cw-pred-title">Prediction will appear here</p>
                <p class="cw-pred-sub">Submit applicant information to get a prediction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        pred = result["pred"]
        ap = result["approval_prob"]
        conf = result["confidence"]
        inp = result["inputs"]
        risk_tier = "Low Risk" if ap >= 70 else ("Moderate Risk" if ap >= 40 else "High Risk")

        check_svg = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>'
        cross_svg = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>'

        if pred == 1:
            box_cls, ring_cls, icon = "cw-pred-approved", "cw-ring-green", check_svg
            title = "Loan Approved"
            subtitle = "This applicant profile meets the model's approval threshold."
        else:
            box_cls, ring_cls, icon = "cw-pred-rejected", "cw-ring-red", cross_svg
            title = "Loan Not Approved"
            subtitle = "This applicant profile carries elevated risk based on the model."

        st.markdown(
            f"""
            <div class="cw-pred-box {box_cls}">
                <div class="cw-icon-ring {ring_cls}">{icon}</div>
                <p class="cw-pred-title">{title}</p>
                <p class="cw-pred-sub">{subtitle}</p>
                <div class="cw-prob-pill-row">
                    <div class="cw-mini-stat">
                        <div class="cw-mini-label">Approval Probability</div>
                        <div class="cw-mini-value">{ap:.1f}%</div>
                    </div>
                    <div class="cw-mini-stat">
                        <div class="cw-mini-label">Model Confidence</div>
                        <div class="cw-mini-value">{conf:.1f}%</div>
                    </div>
                    <div class="cw-mini-stat">
                        <div class="cw-mini-label">Risk Assessment</div>
                        <div class="cw-mini-value">{risk_tier}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Progress bar visual for approval probability
        st.progress(min(max(ap / 100.0, 0.0), 1.0))

        # Key decision drivers card
        factors = evaluate_factors(inp)
        items_html = "".join(
            f'<div class="cw-factor-item"><span style="color:#d1d5db;">{html.escape(label)}</span>'
            f'<span class="{cls}">{html.escape(val)}</span></div>'
            for label, val, cls in factors
        )
        st.markdown(
            f"""
            <div class="cw-factors">
                <div class="cw-section-label">Key Applicant Risk Factors</div>
                {items_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if inp["Applicant_Income"] > 19_988 or inp["Credit_Score"] > 799 or inp["Credit_Score"] < 550:
            st.caption(
                "Note: One or more inputs are outside the training data range "
                "(Income: ₹2,009–₹19,988, Credit Score: 550–799). Predictions extrapolate linearly from the scaled features."
            )

    st.markdown(
        f'<div class="cw-footnote">Live prediction powered by <b>{model_display_name}</b> '
        f'({len(feature_names)} engineered features, StandardScaler). '
        f'For educational and minor-project demonstration purposes.</div>',
        unsafe_allow_html=True,
    )


# ===========================================================================
# TAB 2: ANALYTICS & MODEL INSIGHTS
# ===========================================================================
with tab_analytics:
    bench_df, cms, corr_series = compute_model_benchmarks()

    total_rows = len(clean_df)
    approved_rate = (clean_df["Loan_Approved"] == "Yes").mean() * 100
    avg_cs_yes = clean_df.loc[clean_df["Loan_Approved"] == "Yes", "Credit_Score"].mean()
    best_row = bench_df.sort_values("Precision", ascending=False).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    for col, label, value, note in [
        (k1, "Dataset Records", f"{total_rows:,}", "After missing-value imputation"),
        (k2, "Approval Rate", f"{approved_rate:.1f}%", "Overall historical rate"),
        (k3, "Avg Approved Score", f"{avg_cs_yes:.0f}", "Credit score (Yes class)"),
        (k4, "Best Precision", f"{best_row['Precision']*100:.1f}%", str(best_row["Model"])),
    ]:
        with col:
            st.markdown(
                f"""
                <div class="cw-kpi">
                    <div class="cw-kpi-label">{html.escape(label)}</div>
                    <div class="cw-kpi-value">{html.escape(value)}</div>
                    <div class="cw-kpi-note">{html.escape(note)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        counts = clean_df["Loan_Approved"].value_counts().reset_index()
        counts.columns = ["Status", "Count"]
        fig_donut = px.pie(
            counts,
            names="Status",
            values="Count",
            hole=0.58,
            color="Status",
            color_discrete_map={"Yes": "#10b981", "No": "#374151"},
        )
        fig_donut.update_traces(textinfo="percent+label", textfont_color="#f9fafb")
        st.plotly_chart(
            plotly_dark_layout(fig_donut, 320, "Loan Approval Split"),
            width="stretch",
        )

    with c2:
        fig_cs = px.histogram(
            clean_df,
            x="Credit_Score",
            color="Loan_Approved",
            barmode="overlay",
            nbins=22,
            color_discrete_map={"Yes": "#10b981", "No": "#ef4444"},
            opacity=0.72,
        )
        st.plotly_chart(
            plotly_dark_layout(fig_cs, 320, "Credit Score Distribution by Approval"),
            width="stretch",
        )

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        purpose_rate = (
            clean_df.groupby("Loan_Purpose")["Loan_Approved"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .sort_values()
            .reset_index(name="Approval Rate (%)")
        )
        fig_purp = px.bar(
            purpose_rate,
            x="Approval Rate (%)",
            y="Loan_Purpose",
            orientation="h",
            text_auto=".1f",
            color_discrete_sequence=["#10b981"],
        )
        fig_purp.update_traces(textfont_color="#e5e7eb")
        st.plotly_chart(
            plotly_dark_layout(fig_purp, 320, "Approval Rate by Loan Purpose"),
            width="stretch",
        )

    with c4:
        fig_dti = px.box(
            clean_df,
            x="Loan_Approved",
            y="DTI_Ratio",
            color="Loan_Approved",
            color_discrete_map={"Yes": "#10b981", "No": "#ef4444"},
        )
        fig_dti.update_layout(showlegend=False)
        st.plotly_chart(
            plotly_dark_layout(fig_dti, 320, "DTI Ratio vs Loan Approval"),
            width="stretch",
        )

    # Model benchmark comparison
    st.markdown("#### Model Comparison (80/20 Split · 27 Engineered Features)")
    mc1, mc2 = st.columns([3, 2], gap="medium")
    with mc1:
        melted = bench_df.melt(
            id_vars="Model",
            value_vars=["Precision", "Recall", "F1 Score", "Accuracy", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_cmp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_map={
                "Logistic Regression": "#10b981",
                "Naive Bayes": "#38bdf8",
                "KNN (k=5)": "#6b7280",
            },
        )
        fig_cmp.update_yaxes(range=[0.4, 1.0])
        st.plotly_chart(
            plotly_dark_layout(fig_cmp, 340, "Classifier Metrics Comparison"),
            width="stretch",
        )

    with mc2:
        active_cm_name = (
            "Logistic Regression"
            if model_display_name == "LogisticRegression"
            else ("Naive Bayes" if model_display_name == "GaussianNB" else "KNN (k=5)")
        )
        cm = cms[active_cm_name]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Pred: No", "Pred: Yes"],
                y=["Actual: No", "Actual: Yes"],
                colorscale=[[0, "#0f172a"], [1, "#10b981"]],
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 16, "color": "#ffffff"},
                showscale=False,
            )
        )
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(
            plotly_dark_layout(fig_cm, 340, f"Confusion Matrix · {active_cm_name}"),
            width="stretch",
        )

    st.dataframe(
        bench_df.style.format(
            {
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1 Score": "{:.4f}",
                "Accuracy": "{:.4f}",
                "ROC-AUC": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    # Top feature correlations
    top_corr = pd.concat([corr_series.head(6), corr_series.tail(6)]).sort_values()
    fig_corr = px.bar(
        x=top_corr.values,
        y=top_corr.index,
        orientation="h",
        color=top_corr.values,
        color_continuous_scale=["#ef4444", "#374151", "#10b981"],
        color_continuous_midpoint=0,
    )
    fig_corr.update_layout(coloraxis_showscale=False, xaxis_title="Correlation with Loan_Approved", yaxis_title="")
    st.plotly_chart(
        plotly_dark_layout(fig_corr, 360, "Strongest Feature Correlations with Loan Approval"),
        width="stretch",
    )


# ===========================================================================
# TAB 3: DATA EXPLORER
# ===========================================================================
with tab_data:
    st.markdown("#### Explore `loan_approval_data.csv`")
    df_view = raw_df.copy()

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        status_filter = st.multiselect(
            "Loan approval status",
            options=sorted(df_view["Loan_Approved"].dropna().unique().tolist()),
            default=sorted(df_view["Loan_Approved"].dropna().unique().tolist()),
        )
    with fc2:
        purpose_filter = st.multiselect(
            "Loan purpose",
            options=sorted(df_view["Loan_Purpose"].dropna().unique().tolist()),
            default=[],
            placeholder="All purposes",
        )
    with fc3:
        min_cs, max_cs = int(df_view["Credit_Score"].min()), int(df_view["Credit_Score"].max())
        cs_range = st.slider("Credit score range", min_cs, max_cs, (min_cs, max_cs))

    filtered = df_view[
        df_view["Loan_Approved"].isin(status_filter)
        & df_view["Credit_Score"].between(cs_range[0], cs_range[1])
    ]
    if purpose_filter:
        filtered = filtered[filtered["Loan_Purpose"].isin(purpose_filter)]

    st.caption(f"Showing **{len(filtered):,}** of **{len(df_view):,}** records")
    st.dataframe(filtered, width="stretch", height=430)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download filtered CSV",
        data=csv_bytes,
        file_name="credit_wise_filtered.csv",
        mime="text/csv",
    )
