import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PCOS Predictor AI",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: linear-gradient(135deg, #fdf0f8 0%, #f0f4ff 100%); }

    .hero-box {
        background: linear-gradient(135deg, #c0392b 0%, #8e44ad 50%, #2980b9 100%);
        border-radius: 20px;
        padding: 2.5rem 2rem;
        color: white;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(142,68,173,0.25);
    }
    .hero-box h1 { font-size: 2.4rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
    .hero-box p  { font-size: 1.05rem; margin-top: 0.5rem; opacity: 0.9; }

    .section-card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 16px rgba(0,0,0,0.06);
        border-left: 4px solid #8e44ad;
    }
    .section-card h3 {
        color: #8e44ad;
        margin-top: 0;
        font-weight: 600;
        font-size: 1.1rem;
    }

    .risk-low  { background: linear-gradient(135deg,#27ae60,#2ecc71); color:white; }
    .risk-med  { background: linear-gradient(135deg,#f39c12,#f1c40f); color:white; }
    .risk-high { background: linear-gradient(135deg,#e74c3c,#c0392b); color:white; }

    .result-box {
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.12);
    }
    .result-box h2 { font-size: 1.8rem; font-weight: 700; margin: 0 0 0.5rem; }
    .result-box .prob { font-size: 3.5rem; font-weight: 800; }
    .result-box p  { margin: 0.3rem 0 0; font-size: 1rem; opacity: 0.9; }

    .metric-mini {
        background: #f8f0ff;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        text-align: center;
        border: 1px solid #e0c9f0;
    }
    .metric-mini .val { font-size: 1.8rem; font-weight: 700; color: #8e44ad; }
    .metric-mini .lbl { font-size: 0.8rem; color: #666; margin-top: 2px; }

    .tip-card {
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin: 0.4rem 0;
        font-size: 0.95rem;
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
    }
    .tip-green { background:#eafaf1; border-left:3px solid #27ae60; color:#1a5e36; }
    .tip-blue  { background:#eaf4fd; border-left:3px solid #2980b9; color:#1a3f5e; }
    .tip-orange{ background:#fef9e7; border-left:3px solid #f39c12; color:#6e4f00; }
    .tip-red   { background:#fdedec; border-left:3px solid #e74c3c; color:#6e1e1a; }
    .tip-purple{ background:#f5eef8; border-left:3px solid #8e44ad; color:#4a235a; }

    .stButton>button {
        background: linear-gradient(135deg,#8e44ad,#c0392b);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2.5rem;
        font-size: 1.1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s;
        box-shadow: 0 4px 16px rgba(142,68,173,0.3);
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(142,68,173,0.45); }

    .sidebar-info {
        background: linear-gradient(135deg,#f5eef8,#fdf0f8);
        border-radius: 12px;
        padding: 1rem;
        font-size: 0.88rem;
        color: #555;
        line-height: 1.6;
    }

    div[data-testid="stProgress"] > div > div {
        background: linear-gradient(90deg,#8e44ad,#c0392b) !important;
    }
    .stSlider .st-bx { color: #8e44ad; }

    footer { display:none; }
</style>
""", unsafe_allow_html=True)

# ─── Load Model ───────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model   = joblib.load(os.path.join(BASE_DIR, "pcos_model.pkl"))
    scaler  = joblib.load(os.path.join(BASE_DIR, "pcos_scaler.pkl"))
    with open(os.path.join(BASE_DIR, "pcos_features.json")) as f:
        features = json.load(f)
    return model, scaler, features

model, scaler, features = load_model()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌸 PCOS Predictor AI")
    st.markdown("""
    <div class='sidebar-info'>
    This tool uses a <b>Random Forest AI model</b> trained on 539 clinical cases 
    to assess your PCOS risk based on symptoms, lifestyle, and health metrics.<br><br>
    <b>Model Accuracy: 89.8%</b><br>
    <b>Dataset: 539 patients</b><br>
    <b>Algorithm: Random Forest</b>
    <br><br>
    ⚠️ <i>This is not a medical diagnosis. Always consult a healthcare professional.</i>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📋 What is PCOS?")
    st.markdown("""
    <div class='sidebar-info'>
    Polycystic Ovary Syndrome (PCOS) is a hormonal disorder affecting up to 
    <b>1 in 10 women</b> of reproductive age. Early detection helps manage 
    symptoms effectively.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔑 Key Risk Factors")
    for item in ["Irregular menstrual cycles", "Elevated BMI / weight gain",
                 "Excess hair growth or hair loss", "Acne / skin darkening",
                 "High AMH or LH levels", "Multiple follicles on ovaries"]:
        st.markdown(f"• {item}")

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-box'>
    <h1>🌸 PCOS Risk Prediction AI</h1>
    <p>AI-powered screening tool · 89.8% accuracy · Trained on real clinical data</p>
</div>
""", unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🩺 Risk Assessment", "📊 Analytics Dashboard", "ℹ️ About PCOS"])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 – INPUT FORM
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Fill in your health details below for an instant AI risk assessment")
    st.caption("Fields marked with ⚕️ are medical — fill them only if you have test results. Others use reasonable defaults.")

    # ── SECTION 1: Basic Info ──────────────────────────────────────────────────
    st.markdown("<div class='section-card'><h3>👤 Basic Information</h3>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age (years)", 15, 55, 25, help="Your current age")
    with c2:
        weight = st.number_input("Weight (kg)", 30.0, 200.0, 65.0, step=0.5)
    with c3:
        height = st.number_input("Height (cm)", 130.0, 220.0, 160.0, step=0.5)

    bmi = weight / ((height / 100) ** 2)
    c1, c2, c3 = st.columns(3)
    with c1:
        bmi_color = "#27ae60" if bmi < 25 else ("#f39c12" if bmi < 30 else "#e74c3c")
        st.markdown(f"""<div class='metric-mini'>
            <div class='val' style='color:{bmi_color}'>{bmi:.1f}</div>
            <div class='lbl'>Calculated BMI</div></div>""", unsafe_allow_html=True)
    with c2:
        waist = st.number_input("Waist (inches)", 20.0, 60.0, 30.0, step=0.5)
    with c3:
        hip   = st.number_input("Hip (inches)", 25.0, 70.0, 38.0, step=0.5)
    whr = waist / hip
    st.markdown("</div>", unsafe_allow_html=True)

    # ── SECTION 2: Menstrual & Symptoms ───────────────────────────────────────
    st.markdown("<div class='section-card'><h3>🩸 Menstrual & Symptoms</h3>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        cycle_type    = st.selectbox("Menstrual Cycle", ["Regular (R)", "Irregular (I)"])
        cycle_r_i     = 2 if cycle_type == "Irregular (I)" else 4
        cycle_length  = st.slider("Cycle Length (days)", 20, 90, 28)
    with c2:
        weight_gain   = st.radio("Unexplained Weight Gain?", ["No", "Yes"], horizontal=True)
        hair_growth   = st.radio("Excess Hair Growth (face/body)?", ["No", "Yes"], horizontal=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        skin_dark  = st.radio("Skin Darkening?", ["No", "Yes"], horizontal=True)
    with c2:
        hair_loss  = st.radio("Hair Loss / Thinning?", ["No", "Yes"], horizontal=True)
    with c3:
        pimples    = st.radio("Acne / Pimples?", ["No", "Yes"], horizontal=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── SECTION 3: Lifestyle ──────────────────────────────────────────────────
    st.markdown("<div class='section-card'><h3>🥗 Lifestyle Habits</h3>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fast_food = st.radio("Regular Fast Food Consumption?", ["No", "Yes"], horizontal=True)
    with c2:
        exercise  = st.radio("Regular Exercise?", ["No", "Yes"], horizontal=True)

    c1, c2 = st.columns(2)
    with c1:
        pulse = st.slider("Resting Pulse Rate (bpm)", 50, 120, 72)
    with c2:
        hb    = st.number_input("Hemoglobin (g/dL) — optional", 7.0, 18.0, 12.5, step=0.1)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── SECTION 4: Lab Results (optional) ─────────────────────────────────────
    st.markdown("<div class='section-card'><h3>⚕️ Lab / Ultrasound Results <small style='font-weight:400;color:#999'>(optional — use defaults if unavailable)</small></h3>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        fsh   = st.number_input("FSH (mIU/mL)", 0.0, 50.0, 5.0, step=0.1,
                                help="Follicle Stimulating Hormone — typical: 3–10")
        lh    = st.number_input("LH (mIU/mL)", 0.0, 60.0, 5.0, step=0.1,
                                help="Luteinizing Hormone — typical: 2–15")
    with c2:
        amh   = st.number_input("AMH (ng/mL)", 0.0, 20.0, 2.5, step=0.1,
                                help="Anti-Müllerian Hormone — high (>4.5) suggests PCOS")
        tsh   = st.number_input("TSH (mIU/L)", 0.0, 10.0, 2.0, step=0.1,
                                help="Thyroid Stimulating Hormone — typical: 0.4–4.0")
    with c3:
        foll_l = st.slider("Follicle Count (Left Ovary)", 0, 30, 5,
                           help="From ultrasound — ≥12 suggests PCOS")
        foll_r = st.slider("Follicle Count (Right Ovary)", 0, 30, 5)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── PREDICT BUTTON ────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    predict_col = st.columns([1, 2, 1])[1]
    with predict_col:
        predict_btn = st.button("🔮 Predict My PCOS Risk", use_container_width=True)

    if predict_btn:
        # Build input vector matching training features
        fsl_ratio = fsh / lh if lh > 0 else 1.0

        input_data = {
            ' Age (yrs)':             age,
            'BMI':                    bmi,
            'Cycle(R/I)':             cycle_r_i,
            'Cycle length(days)':     cycle_length,
            'Weight gain(Y/N)':       1 if weight_gain == "Yes" else 0,
            'hair growth(Y/N)':       1 if hair_growth  == "Yes" else 0,
            'Skin darkening (Y/N)':   1 if skin_dark    == "Yes" else 0,
            'Hair loss(Y/N)':         1 if hair_loss    == "Yes" else 0,
            'Pimples(Y/N)':           1 if pimples      == "Yes" else 0,
            'Fast food (Y/N)':        1 if fast_food    == "Yes" else 0,
            'Reg.Exercise(Y/N)':      1 if exercise     == "Yes" else 0,
            'Waist:Hip Ratio':        whr,
            'Hb(g/dl)':               hb,
            'Pulse rate(bpm) ':       pulse,
            'FSH(mIU/mL)':            fsh,
            'LH(mIU/mL)':             lh,
            'AMH(ng/mL)':             amh,
            'TSH (mIU/L)':            tsh,
            'Follicle No. (L)':       foll_l,
            'Follicle No. (R)':       foll_r,
        }

        X_in   = pd.DataFrame([input_data])[features]
        X_sc   = scaler.transform(X_in)
        prob   = model.predict_proba(X_sc)[0][1]
        pred   = model.predict(X_sc)[0]
        risk   = "Low" if prob < 0.35 else ("Medium" if prob < 0.65 else "High")

        # ── RESULT BOX ────────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        risk_class = {"Low": "risk-low", "Medium": "risk-med", "High": "risk-high"}[risk]
        emoji      = {"Low": "✅", "Medium": "⚠️", "High": "🚨"}[risk]
        msg        = {
            "Low":    "No strong PCOS indicators detected. Keep up your healthy habits!",
            "Medium": "Some PCOS indicators present. Consider consulting a gynecologist.",
            "High":   "Multiple PCOS indicators detected. Please consult a doctor promptly.",
        }[risk]

        st.markdown(f"""
        <div class='result-box {risk_class}'>
            <h2>{emoji} {risk} Risk of PCOS</h2>
            <div class='prob'>{prob*100:.1f}%</div>
            <p>Predicted probability of PCOS</p>
            <p style='margin-top:1rem;font-size:1.05rem;font-weight:500'>{msg}</p>
        </div>
        """, unsafe_allow_html=True)

        # ── RISK BREAKDOWN BAR ────────────────────────────────────────────────
        st.markdown("#### 📊 Risk Breakdown")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("PCOS Probability", f"{prob*100:.1f}%")
        with col2:
            st.metric("Risk Category", risk)
        with col3:
            st.metric("BMI Category",
                "Underweight" if bmi < 18.5 else
                ("Normal" if bmi < 25 else ("Overweight" if bmi < 30 else "Obese")))

        st.progress(min(prob, 1.0))

        # ── SYMPTOM SUMMARY ───────────────────────────────────────────────────
        symptom_flags = {
            "Weight Gain": weight_gain == "Yes",
            "Excess Hair Growth": hair_growth == "Yes",
            "Skin Darkening": skin_dark == "Yes",
            "Hair Loss": hair_loss == "Yes",
            "Acne / Pimples": pimples == "Yes",
            "Irregular Cycle": cycle_type == "Irregular (I)",
            "High Follicle Count": foll_l >= 12 or foll_r >= 12,
            "High AMH": amh > 4.5,
            "High LH/FSH Ratio": (lh / fsh > 2) if fsh > 0 else False,
        }
        present = [k for k, v in symptom_flags.items() if v]

        if present:
            st.markdown(f"**⚠️ {len(present)} PCOS indicator(s) detected:**")
            cols = st.columns(3)
            for i, sym in enumerate(present):
                cols[i % 3].markdown(
                    f"<div style='background:#fdedec;border-radius:8px;padding:0.5rem 0.8rem;"
                    f"margin:3px 0;font-size:0.9rem;color:#922b21'>🔴 {sym}</div>",
                    unsafe_allow_html=True)
        else:
            st.markdown("**✅ No prominent PCOS symptoms detected**")

        # ── RECOMMENDATIONS ───────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 💡 Personalised Recommendations")

        recs_green, recs_blue, recs_orange, recs_red = [], [], [], []

        if exercise == "No":
            recs_green.append("🏃 Aim for 150 min/week of moderate aerobic exercise — it significantly reduces PCOS symptoms.")
        else:
            recs_green.append("🏃 Great job exercising regularly! Keep it up — maintain consistency.")

        if fast_food == "Yes":
            recs_orange.append("🥗 Reduce fast food and processed sugar. Opt for anti-inflammatory foods: leafy greens, berries, whole grains.")

        if bmi >= 25:
            recs_orange.append(f"⚖️ Your BMI is {bmi:.1f} ({('Overweight' if bmi<30 else 'Obese')}). Even 5–10% weight loss can restore hormonal balance.")

        if cycle_type == "Irregular (I)":
            recs_red.append("📅 Track your periods using a cycle app. Irregular cycles >35 days or <21 days should be evaluated by a doctor.")

        if amh > 4.5:
            recs_red.append(f"🔬 Your AMH ({amh} ng/mL) is elevated (normal <4.5). This is a strong PCOS marker — please consult an endocrinologist.")

        if foll_l >= 12 or foll_r >= 12:
            recs_red.append("🔴 Follicle count ≥12 on either ovary is a clinical PCOS criterion. Please seek a gynaecological assessment.")

        if lh / fsh > 2 and fsh > 0:
            recs_blue.append(f"📋 LH/FSH ratio = {lh/fsh:.1f} (>2 is associated with PCOS). Discuss hormonal testing with your doctor.")

        recs_blue.append("🧘 Manage stress via yoga, meditation, or mindfulness — high cortisol worsens PCOS symptoms.")
        recs_blue.append("😴 Prioritise 7–9 hours of quality sleep — poor sleep disrupts insulin and sex hormones.")

        if skin_dark == "Yes":
            recs_orange.append("🌿 Skin darkening (acanthosis nigricans) may indicate insulin resistance. Request a fasting glucose & insulin test.")

        for tip in recs_green:
            st.markdown(f"<div class='tip-card tip-green'>{tip}</div>", unsafe_allow_html=True)
        for tip in recs_blue:
            st.markdown(f"<div class='tip-card tip-blue'>{tip}</div>", unsafe_allow_html=True)
        for tip in recs_orange:
            st.markdown(f"<div class='tip-card tip-orange'>{tip}</div>", unsafe_allow_html=True)
        for tip in recs_red:
            st.markdown(f"<div class='tip-card tip-red'>{tip}</div>", unsafe_allow_html=True)

        # Disclaimer
        st.markdown("""
        <div style='background:#f8f9fa;border-radius:10px;padding:1rem;margin-top:1.5rem;
             border-left:4px solid #bdc3c7;font-size:0.85rem;color:#666'>
        ⚠️ <b>Disclaimer:</b> This AI prediction is for informational screening purposes only and 
        does not constitute a medical diagnosis. PCOS is diagnosed by a healthcare professional 
        using the Rotterdam criteria. Please consult a gynaecologist or endocrinologist for 
        proper evaluation.
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 – ANALYTICS DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📊 Dataset Analytics & Model Insights")
    st.caption("Visual analysis based on the 539-patient clinical dataset used to train this model.")

    try:
        has_mpl = False
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
            has_mpl = True
        except ImportError:
            pass

        # Load bundled CSV (ships alongside the app — no external file path needed)
        data_path = os.path.join(BASE_DIR, 'pcos_chart_data.csv')
        df = pd.read_csv(data_path)
        df['AMH(ng/mL)'] = pd.to_numeric(df['AMH(ng/mL)'], errors='coerce')
        df = df.dropna(subset=['BMI', 'PCOS (Y/N)'])

        pcos     = df[df['PCOS (Y/N)'] == 1]
        no_pcos  = df[df['PCOS (Y/N)'] == 0]

        if has_mpl:
            purple = '#8e44ad'
            teal   = '#16a085'
            pink   = '#e91e8c'

            # ── Row 1: Prevalence + BMI Distribution ──────────────────────────
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 🩺 PCOS Prevalence in Dataset")
                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor('white')
                sizes  = [len(no_pcos), len(pcos)]
                labels = ['No PCOS', 'PCOS']
                colors = [teal, purple]
                wedges, texts, autotexts = ax.pie(
                    sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                    startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
                for at in autotexts:
                    at.set_fontsize(13); at.set_fontweight('bold'); at.set_color('white')
                ax.set_title(f'Total: {len(df)} patients', fontsize=11, color='#555')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with col2:
                st.markdown("#### 📏 BMI Distribution by PCOS Status")
                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor('white')
                bmi_bins = np.arange(14, 46, 1.5)
                ax.hist(no_pcos['BMI'].dropna(), bins=bmi_bins, alpha=0.7,
                        color=teal, label='No PCOS', edgecolor='white')
                ax.hist(pcos['BMI'].dropna(), bins=bmi_bins, alpha=0.7,
                        color=purple, label='PCOS', edgecolor='white')
                ax.axvline(pcos['BMI'].mean(), color=purple, linestyle='--', lw=1.5,
                           label=f'PCOS avg: {pcos["BMI"].mean():.1f}')
                ax.axvline(no_pcos['BMI'].mean(), color=teal, linestyle='--', lw=1.5,
                           label=f'No PCOS avg: {no_pcos["BMI"].mean():.1f}')
                ax.set_xlabel('BMI'); ax.set_ylabel('Count')
                ax.legend(fontsize=9); ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # ── Row 2: Feature Importance + Symptom Prevalence ────────────────
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 🔑 Top Feature Importances (AI Model)")
                feat_imp = dict(zip(features, model.feature_importances_))
                sorted_fi = sorted(feat_imp.items(), key=lambda x: x[1])[-10:]
                names = [k.strip().replace('(Y/N)', '').replace('(mIU/mL)', '')
                          .replace('(ng/mL)', '').strip() for k, v in sorted_fi]
                vals  = [v for k, v in sorted_fi]

                fig, ax = plt.subplots(figsize=(5, 4.5))
                fig.patch.set_facecolor('white')
                colors_bar = [purple if v == max(vals) else '#c39bd3' for v in vals]
                bars = ax.barh(names, vals, color=colors_bar, edgecolor='white', height=0.7)
                ax.set_xlabel('Importance Score')
                ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
                ax.tick_params(axis='y', labelsize=9)
                for bar, val in zip(bars, vals):
                    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                            f'{val:.3f}', va='center', fontsize=8, color='#555')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with col2:
                st.markdown("#### 🌡️ Symptom Prevalence: PCOS vs No PCOS")
                sym_cols  = ['Weight gain(Y/N)', 'hair growth(Y/N)',
                             'Skin darkening (Y/N)', 'Hair loss(Y/N)', 'Pimples(Y/N)']
                sym_names = ['Weight Gain', 'Hair Growth', 'Skin Darkening',
                             'Hair Loss', 'Pimples']
                pcos_pct   = [pcos[c].mean() * 100 for c in sym_cols]
                nopcos_pct = [no_pcos[c].mean() * 100 for c in sym_cols]
                x   = np.arange(len(sym_names))
                w   = 0.35
                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor('white')
                ax.bar(x - w/2, pcos_pct,   w, label='PCOS',    color=purple, edgecolor='white')
                ax.bar(x + w/2, nopcos_pct, w, label='No PCOS', color=teal,   edgecolor='white')
                ax.set_xticks(x); ax.set_xticklabels(sym_names, rotation=25, ha='right', fontsize=9)
                ax.set_ylabel('Prevalence (%)')
                ax.legend(fontsize=9); ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # ── Row 3: Age Distribution + AMH ────────────────────────────────
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 👶 Age Distribution by PCOS Status")
                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor('white')
                age_bins = np.arange(15, 50, 2)
                ax.hist(no_pcos[' Age (yrs)'].dropna(), bins=age_bins, alpha=0.7,
                        color=teal, label='No PCOS', edgecolor='white')
                ax.hist(pcos[' Age (yrs)'].dropna(), bins=age_bins, alpha=0.7,
                        color=purple, label='PCOS', edgecolor='white')
                ax.set_xlabel('Age (years)'); ax.set_ylabel('Count')
                ax.legend(fontsize=9); ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with col2:
                st.markdown("#### 🧪 AMH Levels: PCOS vs No PCOS")
                pcos_amh   = pcos['AMH(ng/mL)'].dropna()
                nopcos_amh = no_pcos['AMH(ng/mL)'].dropna()
                fig, ax = plt.subplots(figsize=(5, 4))
                fig.patch.set_facecolor('white')
                amh_bins = np.arange(0, 12, 0.5)
                ax.hist(nopcos_amh, bins=amh_bins, alpha=0.7, color=teal,
                        label=f'No PCOS (avg={nopcos_amh.mean():.1f})', edgecolor='white')
                ax.hist(pcos_amh,   bins=amh_bins, alpha=0.7, color=purple,
                        label=f'PCOS (avg={pcos_amh.mean():.1f})', edgecolor='white')
                ax.axvline(4.5, color='red', linestyle='--', lw=1.5, label='Threshold: 4.5')
                ax.set_xlabel('AMH (ng/mL)'); ax.set_ylabel('Count')
                ax.legend(fontsize=8); ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        else:
            # Fallback: show metrics as table
            st.info("Install matplotlib for charts. Showing summary statistics:")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("PCOS Cases", len(pcos))
                st.metric("No PCOS Cases", len(no_pcos))
                st.metric("PCOS Prevalence", f"{len(pcos)/len(df)*100:.1f}%")
            with col2:
                st.metric("Avg BMI (PCOS)",    f"{pcos['BMI'].mean():.1f}")
                st.metric("Avg BMI (No PCOS)", f"{no_pcos['BMI'].mean():.1f}")
                st.metric("Avg Age (PCOS)",    f"{pcos[' Age (yrs)'].mean():.1f}")

        # ── Summary Stats Table ────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 📋 Key Statistics Summary")
        summary = pd.DataFrame({
            'Metric': ['Age (mean)', 'BMI (mean)', 'Cycle Length (mean)',
                       'AMH (mean)', 'Follicle L (mean)', 'Follicle R (mean)'],
            'PCOS': [
                f"{pcos[' Age (yrs)'].mean():.1f} yrs",
                f"{pcos['BMI'].mean():.1f}",
                f"{pcos['Cycle length(days)'].mean():.1f} days",
                f"{pcos['AMH(ng/mL)'].mean():.2f} ng/mL",
                f"{pcos['Follicle No. (L)'].mean():.1f}",
                f"{pcos['Follicle No. (R)'].mean():.1f}",
            ],
            'No PCOS': [
                f"{no_pcos[' Age (yrs)'].mean():.1f} yrs",
                f"{no_pcos['BMI'].mean():.1f}",
                f"{no_pcos['Cycle length(days)'].mean():.1f} days",
                f"{no_pcos['AMH(ng/mL)'].mean():.2f} ng/mL",
                f"{no_pcos['Follicle No. (L)'].mean():.1f}",
                f"{no_pcos['Follicle No. (R)'].mean():.1f}",
            ]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Could not load analytics: {e}")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 – ABOUT PCOS
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🌺 Understanding Polycystic Ovary Syndrome (PCOS)")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        <div class='section-card'>
        <h3>What is PCOS?</h3>
        Polycystic Ovary Syndrome (PCOS) is one of the most common hormonal disorders in women 
        of reproductive age, affecting <b>8–13% of women globally</b>. It is characterised by a 
        combination of hormonal imbalance, irregular ovulation, and often the presence of multiple 
        small cysts on the ovaries.
        </div>

        <div class='section-card'>
        <h3>🔍 Rotterdam Diagnostic Criteria (2 of 3 needed)</h3>
        Clinical diagnosis requires at least 2 of the following:<br><br>
        <b>1. Oligo/Anovulation</b> — irregular or absent periods<br>
        <b>2. Clinical/Biochemical Hyperandrogenism</b> — elevated androgens, acne, excess hair<br>
        <b>3. Polycystic Ovaries</b> — ≥12 follicles per ovary on ultrasound or increased ovarian volume
        </div>

        <div class='section-card'>
        <h3>⚡ Common Symptoms</h3>
        • Irregular, infrequent, or prolonged menstrual cycles<br>
        • Excess androgen — hirsutism (face/body hair), acne, scalp hair thinning<br>
        • Polycystic ovaries on ultrasound<br>
        • Weight gain and difficulty losing weight<br>
        • Skin darkening (acanthosis nigricans) — often at neck, groin, armpits<br>
        • Mood swings, fatigue, depression
        </div>

        <div class='section-card'>
        <h3>💊 Treatment & Management</h3>
        PCOS has no cure, but symptoms are highly manageable:<br><br>
        <b>Lifestyle:</b> Weight loss (even 5–10%) restores hormonal balance in many women<br>
        <b>Medications:</b> Birth control pills, Metformin, anti-androgens, Clomiphene<br>
        <b>Diet:</b> Low-GI diet reduces insulin resistance<br>
        <b>Exercise:</b> Improves insulin sensitivity and reduces androgen levels<br>
        <b>Mental Health:</b> Therapy and support groups for emotional wellbeing
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='section-card'>
        <h3>📊 Global Impact</h3>
        <div class='metric-mini'><div class='val'>1 in 10</div><div class='lbl'>women of reproductive age affected</div></div><br>
        <div class='metric-mini'><div class='val'>70%</div><div class='lbl'>cases go undiagnosed</div></div><br>
        <div class='metric-mini'><div class='val'>2–3×</div><div class='lbl'>higher risk of Type 2 Diabetes</div></div><br>
        <div class='metric-mini'><div class='val'>4–7×</div><div class='lbl'>higher risk of endometrial cancer (if untreated)</div></div>
        </div>

        <div class='section-card'>
        <h3>🧬 Key Hormones Involved</h3>
        <b>LH ↑</b> — Stimulates excess androgen production<br><br>
        <b>FSH ↓</b> — Prevents normal follicle maturation<br><br>
        <b>AMH ↑</b> — Reflects excess follicle pool<br><br>
        <b>Insulin ↑</b> — Drives androgen excess<br><br>
        <b>Androgens ↑</b> — Cause hirsutism, acne, hair loss
        </div>

        <div class='section-card'>
        <h3>🩺 When to See a Doctor</h3>
        <div class='tip-card tip-red'>🔴 Periods >35 days apart or fewer than 8 per year</div>
        <div class='tip-card tip-red'>🔴 Difficulty getting pregnant for >12 months</div>
        <div class='tip-card tip-orange'>⚠️ Sudden unexplained weight gain</div>
        <div class='tip-card tip-orange'>⚠️ Rapid increase in facial/body hair</div>
        <div class='tip-card tip-blue'>ℹ️ Family history of PCOS or diabetes</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='background:#fdf6ff;border-radius:14px;padding:1.2rem 1.5rem;
         border:1px solid #e0c9f0;margin-top:0.5rem;font-size:0.9rem;color:#555;line-height:1.8'>
    <b>🤖 About This AI Model</b><br>
    This tool uses a <b>Random Forest Classifier</b> trained on a clinical dataset of 539 patients 
    (177 with PCOS, 362 without). The model achieves <b>89.8% accuracy</b> with precision 0.85 and 
    recall 0.83 on the PCOS class. Features include BMI, menstrual history, symptoms, lifestyle 
    factors, and hormone levels. The most predictive features are follicle count, weight gain, 
    skin darkening, AMH levels, and cycle length.
    </div>
    """, unsafe_allow_html=True)
