"""Aurelia — 3D Animated Quantitative Risk Engine for Bank Customer Churn.

A bespoke dark obsidian & brushed champagne-gold interface featuring:
- Interactive 3D draggable rotating Risk Sphere (HTML5 3D projection canvas)
  that reacts live to the customer's churn probability & alert threshold.
- Mouse-parallax 3D perspective tilt cards with specular light sweep.
- Staggered entrance & count-up animations, animated SHAP force bars,
  and an animated live What-If intervention bridge.
- Matching obsidian-themed matplotlib visualizations across Portfolio,
  Drivers, and Model Ledger views.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    TEST_PREDICTIONS_PATH,
    VALID_GENDERS,
    VALID_GEOGRAPHIES,
)
from src.scoring import (
    get_feature_importance,
    get_model_summary,
    get_probability_distribution,
    score_customer,
    simulate_what_if,
)

# ---------------------------------------------------------------------------
# Page setup & visual tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Aurelia — 3D Churn Risk Engine",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BG = "#070B11"
SURFACE = "#0E1520"
SURFACE_2 = "#131C2B"
BORDER = "rgba(216, 177, 104, 0.20)"
BORDER_SOFT = "rgba(255, 255, 255, 0.08)"
TEXT = "#EDF1F6"
MUTED = "#8A97A8"
GOLD = "#D8B168"
TEAL = "#2CE0B8"
AMBER = "#F5A623"
CORAL = "#FF4D5A"

RISK_COLORS = {"Low": TEAL, "Medium": AMBER, "High": CORAL}

PERSONAS = {
    "German Saver": {
        "CreditScore": 619,
        "Geography": "Germany",
        "Gender": "Female",
        "Age": 48,
        "Tenure": 3,
        "Balance": 125000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 95000.0,
    },
    "Dormant Mid-Age": {
        "CreditScore": 580,
        "Geography": "France",
        "Gender": "Male",
        "Age": 52,
        "Tenure": 6,
        "Balance": 0.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 72000.0,
    },
    "Stable Anchor": {
        "CreditScore": 715,
        "Geography": "Spain",
        "Gender": "Female",
        "Age": 34,
        "Tenure": 7,
        "Balance": 84000.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 110000.0,
    },
}

FRIENDLY_NAMES = {
    "NumOfProducts": "Products held",
    "Age": "Customer age",
    "IsActiveMember": "Active status",
    "Gender_Female": "Gender: Female",
    "Gender_Male": "Gender: Male",
    "Balance": "Account balance",
    "BalanceToSalaryRatio": "Balance / salary",
    "Geography_Germany": "Region: Germany",
    "Geography_France": "Region: France",
    "Geography_Spain": "Region: Spain",
    "TenureToAgeRatio": "Tenure / age",
    "EngagementProductInteraction": "Active × products",
    "CreditScore": "Credit score",
    "Tenure": "Tenure (yrs)",
    "EstimatedSalary": "Est. salary",
    "HasCrCard": "Credit card",
    "AgeTenureInteraction": "Age × tenure",
    "ProductDensity": "Product density",
    "ZeroBalanceFlag": "Zero balance",
}

# ---------------------------------------------------------------------------
# Global CSS — Obsidian Vault, 3D Perspective, Keyframe Animations
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Space Grotesk', -apple-system, sans-serif;
        color: {TEXT};
    }}

    /* Hide Streamlit default chrome */
    section[data-testid="stSidebar"] {{ display: none; }}
    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}
    header[data-testid="stHeader"] {{ background: transparent; }}

    /* Animated atmospheric obsidian background with subtle moving grid + glow orbs */
    .stApp {{
        background:
            radial-gradient(900px 500px at 12% -5%, rgba(216,177,104,0.11), transparent 60%),
            radial-gradient(800px 520px at 90% 10%, rgba(44,224,184,0.08), transparent 58%),
            radial-gradient(700px 420px at 50% 105%, rgba(255,77,90,0.07), transparent 60%),
            {BG};
        overflow-x: hidden;
    }}
    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        pointer-events: none;
        background-image:
            linear-gradient(rgba(216,177,104,0.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(216,177,104,0.035) 1px, transparent 1px);
        background-size: 56px 56px;
        mask-image: radial-gradient(ellipse 80% 65% at 50% 20%, #000 35%, transparent 100%);
        animation: gridDrift 26s linear infinite;
        z-index: 0;
    }}
    @keyframes gridDrift {{
        0% {{ background-position: 0px 0px; }}
        100% {{ background-position: 56px 56px; }}
    }}

    @keyframes riseIn {{
        0% {{ opacity: 0; transform: translateY(18px) rotateX(6deg) scale(0.985); }}
        100% {{ opacity: 1; transform: translateY(0) rotateX(0deg) scale(1); }}
    }}
    @keyframes shimmer {{
        0% {{ transform: translateX(-120%); }}
        100% {{ transform: translateX(220%); }}
    }}
    @keyframes pulseDot {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(44,224,184,0.65); opacity: 1; }}
        50% {{ box-shadow: 0 0 0 7px rgba(44,224,184,0); opacity: 0.7; }}
    }}
    @keyframes barGrowPos {{
        from {{ transform: scaleX(0); transform-origin: left center; }}
        to {{ transform: scaleX(1); transform-origin: left center; }}
    }}
    @keyframes barGrowNeg {{
        from {{ transform: scaleX(0); transform-origin: right center; }}
        to {{ transform: scaleX(1); transform-origin: right center; }}
    }}
    @keyframes floatSlow {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-4px); }}
    }}

    .block-container {{
        position: relative;
        z-index: 1;
        max-width: 1280px;
        padding: 1.35rem 2rem 3.2rem 2rem;
    }}

    /* Cinematic Masthead */
    .hero-bar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        padding: 1rem 1.35rem;
        margin-bottom: 1.15rem;
        background: linear-gradient(135deg, rgba(14,21,32,0.88), rgba(19,28,43,0.72));
        border: 1px solid {BORDER};
        border-radius: 16px;
        backdrop-filter: blur(14px);
        box-shadow: 0 18px 45px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.08);
        animation: riseIn 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
        position: relative;
        overflow: hidden;
    }}
    .hero-bar::after {{
        content: "";
        position: absolute;
        top: 0; left: 0; bottom: 0;
        width: 35%;
        background: linear-gradient(90deg, transparent, rgba(216,177,104,0.08), transparent);
        animation: shimmer 7s ease-in-out infinite;
        pointer-events: none;
    }}
    .brand-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.67rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: {GOLD};
    }}
    .live-dot {{
        width: 7px; height: 7px;
        border-radius: 50%;
        background: {TEAL};
        animation: pulseDot 2s ease-in-out infinite;
    }}
    .brand-title {{
        font-family: 'Syne', sans-serif;
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(95deg, #FFFFFF 0%, #F4E6C5 55%, {GOLD} 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.05;
        margin-top: 0.2rem;
    }}
    .brand-sub {{
        font-size: 0.83rem;
        color: {MUTED};
        margin-top: 0.15rem;
    }}
    .hero-stats {{
        display: flex;
        gap: 1.25rem;
        align-items: center;
    }}
    .h-stat {{
        padding: 0.45rem 0.85rem;
        border-radius: 10px;
        background: rgba(7,11,17,0.55);
        border: 1px solid {BORDER_SOFT};
        text-align: right;
    }}
    .h-stat-lbl {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.62rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {MUTED};
    }}
    .h-stat-val {{
        font-family: 'Syne', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: #FFFFFF;
        font-variant-numeric: tabular-nums;
    }}

    /* Floating 3D-feel segmented navigation pills */
    div[data-testid="stRadio"] > div[role="radiogroup"] {{
        display: flex;
        gap: 0.55rem;
        margin-bottom: 1.2rem;
        flex-wrap: wrap;
        perspective: 900px;
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] label {{
        background: rgba(14,21,32,0.78);
        border: 1px solid {BORDER_SOFT};
        border-radius: 10px;
        padding: 0.48rem 1.2rem;
        font-size: 0.84rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        color: {MUTED};
        cursor: pointer;
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
        box-shadow: 0 6px 18px rgba(0,0,0,0.3);
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {{
        transform: translateY(-2px) rotateX(6deg);
        border-color: {GOLD};
        color: #FFFFFF;
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {{
        background: linear-gradient(135deg, #D8B168 0%, #B88B3E 100%);
        border-color: #F2D79A;
        color: #0B0F16 !important;
        box-shadow: 0 10px 28px rgba(216,177,104,0.32), inset 0 1px 0 rgba(255,255,255,0.45);
        transform: translateY(-2px);
    }}
    div[data-testid="stRadio"] > div[role="radiogroup"] label > div:first-child {{
        display: none;
    }}

    /* 3D Glass / Obsidian Cards */
    .stage-3d {{
        perspective: 1200px;
    }}
    .vault-card {{
        background: linear-gradient(160deg, rgba(16,24,37,0.92), rgba(10,15,24,0.88));
        border: 1px solid {BORDER_SOFT};
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(12px);
        box-shadow:
            0 20px 44px rgba(0,0,0,0.48),
            inset 0 1px 0 rgba(255,255,255,0.07);
        transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.32s ease;
        animation: riseIn 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
        position: relative;
        overflow: hidden;
    }}
    .vault-card:hover {{
        transform: translateY(-3px) rotateX(1.2deg);
        border-color: {BORDER};
        box-shadow:
            0 26px 56px rgba(0,0,0,0.58),
            0 0 0 1px rgba(216,177,104,0.14),
            inset 0 1px 0 rgba(255,255,255,0.12);
    }}
    .kicker {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {GOLD};
        margin-bottom: 0.25rem;
    }}
    .card-title {{
        font-family: 'Syne', sans-serif;
        font-size: 1.18rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.65rem;
        letter-spacing: -0.02em;
    }}

    /* 3D Floating KPI Deck */
    .kpi-deck {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.9rem;
        margin-bottom: 1.1rem;
        perspective: 1100px;
    }}
    .kpi-3d {{
        background: linear-gradient(155deg, rgba(18,26,40,0.92), rgba(9,14,22,0.9));
        border: 1px solid {BORDER_SOFT};
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 14px 30px rgba(0,0,0,0.42), inset 0 1px 0 rgba(255,255,255,0.08);
        transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease;
        animation: riseIn 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .kpi-3d:hover {{
        transform: translateY(-5px) rotateX(6deg) rotateY(-2deg);
        border-color: {BORDER};
    }}
    .kpi-3d-lbl {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.63rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {MUTED};
    }}
    .kpi-3d-val {{
        font-family: 'Syne', sans-serif;
        font-size: 1.72rem;
        font-weight: 700;
        color: #FFFFFF;
        font-variant-numeric: tabular-nums;
        margin-top: 0.18rem;
        line-height: 1.1;
    }}
    .kpi-3d-sub {{
        font-size: 0.74rem;
        color: {MUTED};
        margin-top: 0.18rem;
    }}

    /* Animated SHAP Force Bars */
    .shap-item {{
        display: grid;
        grid-template-columns: 140px 1fr 64px;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.52rem;
        font-size: 0.81rem;
    }}
    .shap-name {{
        color: #D8E0EA;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .shap-rail {{
        position: relative;
        height: 14px;
        background: rgba(255,255,255,0.05);
        border-radius: 5px;
        overflow: hidden;
    }}
    .shap-mid {{
        position: absolute;
        left: 50%; top: 0; bottom: 0;
        width: 1px;
        background: rgba(216,177,104,0.35);
    }}
    .shap-fill-pos {{
        position: absolute;
        left: 50%; top: 2px; bottom: 2px;
        background: linear-gradient(90deg, rgba(255,77,90,0.65), {CORAL});
        box-shadow: 0 0 12px rgba(255,77,90,0.45);
        border-radius: 0 4px 4px 0;
        animation: barGrowPos 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .shap-fill-neg {{
        position: absolute;
        right: 50%; top: 2px; bottom: 2px;
        background: linear-gradient(270deg, rgba(44,224,184,0.65), {TEAL});
        box-shadow: 0 0 12px rgba(44,224,184,0.4);
        border-radius: 4px 0 0 4px;
        animation: barGrowNeg 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .shap-num {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        text-align: right;
    }}

    /* Action & What-If Bridge */
    .action-strip {{
        background: rgba(216,177,104,0.07);
        border-left: 3px solid {GOLD};
        border-radius: 0 10px 10px 0;
        padding: 0.75rem 0.95rem;
        font-size: 0.86rem;
        color: #E7ECF3;
        margin-top: 0.65rem;
        line-height: 1.45;
    }}
    .bridge-box {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.7rem;
        margin-top: 0.8rem;
        padding: 0.95rem 1.15rem;
        border-radius: 12px;
        background: linear-gradient(125deg, rgba(7,11,17,0.85), rgba(19,28,43,0.8));
        border: 1px solid {BORDER};
        animation: floatSlow 5s ease-in-out infinite;
    }}

    /* Tactile preset buttons */
    div.stButton > button {{
        background: rgba(14,21,32,0.82);
        border: 1px solid {BORDER_SOFT};
        border-radius: 9px;
        color: #E6ECF5;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.38rem 0.7rem;
        transition: all 0.22s ease;
    }}
    div.stButton > button:hover {{
        border-color: {GOLD};
        color: {GOLD};
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(216,177,104,0.18);
    }}

    @media (max-width: 820px) {{
        .kpi-deck {{ grid-template-columns: repeat(2, 1fr); }}
        .shap-item {{ grid-template-columns: 112px 1fr 56px; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_summary() -> dict:
    return get_model_summary()


@st.cache_data
def load_eda() -> dict:
    with open(EDA_SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(TEST_PREDICTIONS_PATH)


@st.cache_data
def load_importance() -> list[dict]:
    return get_feature_importance(top_n=15)


# ---------------------------------------------------------------------------
# Interactive 3D Risk Core Component (Canvas 3D projection + drag + count-up)
# ---------------------------------------------------------------------------
def render_3d_risk_core(prob_pct: float, tier: str, threshold_pct: float, flag: int, model_name: str):
    color = RISK_COLORS[tier]
    status_label = "OUTREACH FLAGGED" if flag == 1 else "WITHIN SAFE BAND"
    rgb_map = {"Low": "44,224,184", "Medium": "245,166,35", "High": "255,77,90"}
    rgb = rgb_map[tier]

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=JetBrains+Mono:wght@500;700&display=swap');
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        background: transparent;
        font-family: 'Space Grotesk', -apple-system, sans-serif;
        overflow: hidden;
        user-select: none;
      }}
      .stage {{
        position: relative;
        width: 100%;
        height: 300px;
        border-radius: 16px;
        background:
          radial-gradient(280px 220px at 32% 50%, rgba({rgb}, 0.22), transparent 72%),
          linear-gradient(155deg, #0F1725 0%, #090E17 100%);
        border: 1px solid rgba({rgb}, 0.34);
        box-shadow: 0 22px 48px rgba(0,0,0,0.52), inset 0 1px 0 rgba(255,255,255,0.08);
        display: flex;
        align-items: center;
        overflow: hidden;
        cursor: grab;
      }}
      .stage:active {{ cursor: grabbing; }}
      canvas {{
        width: 300px;
        height: 300px;
        flex-shrink: 0;
      }}
      .hud {{
        flex: 1;
        padding: 18px 24px 18px 6px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        z-index: 2;
      }}
      .kicker {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        letter-spacing: 0.16em;
        color: #D8B168;
        text-transform: uppercase;
        margin-bottom: 6px;
      }}
      .score {{
        font-family: 'Syne', sans-serif;
        font-size: 58px;
        font-weight: 800;
        line-height: 0.96;
        letter-spacing: -0.04em;
        color: {color};
        text-shadow: 0 0 28px rgba({rgb}, 0.45);
        font-variant-numeric: tabular-nums;
      }}
      .badges {{
        display: flex;
        gap: 8px;
        margin-top: 12px;
        flex-wrap: wrap;
        align-items: center;
      }}
      .pill {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.1em;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid rgba({rgb}, 0.55);
        background: rgba({rgb}, 0.15);
        color: {color};
      }}
      .status {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        letter-spacing: 0.08em;
        color: #B4C0CF;
      }}
      .meter {{
        margin-top: 18px;
        height: 8px;
        border-radius: 999px;
        background: rgba(255,255,255,0.08);
        position: relative;
        overflow: visible;
      }}
      .meter-fill {{
        height: 100%;
        width: 0%;
        border-radius: 999px;
        background: linear-gradient(90deg, #2CE0B8, #F5A623 55%, #FF4D5A 100%);
        box-shadow: 0 0 14px rgba({rgb}, 0.55);
        transition: width 0.95s cubic-bezier(0.22, 1, 0.36, 1);
      }}
      .meter-thresh {{
        position: absolute;
        top: -5px;
        left: {threshold_pct:.1f}%;
        width: 2px;
        height: 18px;
        background: #FFFFFF;
        box-shadow: 0 0 8px rgba(255,255,255,0.7);
      }}
      .meter-labels {{
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9.5px;
        color: #7D8B9D;
        margin-top: 7px;
      }}
      .hint {{
        position: absolute;
        bottom: 10px;
        left: 16px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9px;
        letter-spacing: 0.12em;
        color: rgba(216,177,104,0.6);
        text-transform: uppercase;
      }}
    </style>
    </head>
    <body>
      <div class="stage" id="stage">
        <canvas id="c" width="600" height="600"></canvas>
        <div class="hud">
          <div class="kicker">3D Risk Core · {model_name}</div>
          <div class="score" id="score">0.0%</div>
          <div class="badges">
            <span class="pill">{tier.upper()} RISK</span>
            <span class="status">{status_label}</span>
          </div>
          <div class="meter">
            <div class="meter-fill" id="mfill"></div>
            <div class="meter-thresh" title="Alert threshold {threshold_pct:.0f}%"></div>
          </div>
          <div class="meter-labels">
            <span>0% SAFE</span>
            <span>ALERT {threshold_pct:.0f}%</span>
            <span>100% EXIT</span>
          </div>
        </div>
        <div class="hint">Drag to rotate 3D core</div>
      </div>

      <script>
        const targetProb = {prob_pct:.2f};
        const riskNorm = Math.max(0.05, Math.min(1, targetProb / 100));
        const scoreEl = document.getElementById('score');
        const fillEl = document.getElementById('mfill');

        // Smooth count-up animation
        const start = performance.now();
        const dur = 850;
        function countUp(now) {{
          const t = Math.min(1, (now - start) / dur);
          const eased = 1 - Math.pow(1 - t, 3);
          scoreEl.textContent = (targetProb * eased).toFixed(1) + '%';
          if (t < 1) requestAnimationFrame(countUp);
        }}
        requestAnimationFrame(countUp);
        setTimeout(() => {{ fillEl.style.width = targetProb.toFixed(1) + '%'; }}, 60);

        // 3D Sphere Projection Engine
        const canvas = document.getElementById('c');
        const ctx = canvas.getContext('2d');
        const W = canvas.width, H = canvas.height;
        const CX = W / 2, CY = H / 2, R = 175;

        // Fibonacci sphere lattice points
        const N = 160;
        const points = [];
        const goldenAngle = Math.PI * (3 - Math.sqrt(5));
        for (let i = 0; i < N; i++) {{
          const y = 1 - (i / (N - 1)) * 2;
          const rad = Math.sqrt(Math.max(0, 1 - y * y));
          const theta = goldenAngle * i;
          points.push({{
            x: Math.cos(theta) * rad,
            y: y,
            z: Math.sin(theta) * rad,
            pulse: Math.random() * Math.PI * 2
          }});
        }}

        // 2 orbital rings
        const ring1 = [], ring2 = [];
        for (let i = 0; i < 90; i++) {{
          const a = (i / 90) * Math.PI * 2;
          ring1.push({{ x: Math.cos(a) * 1.24, y: Math.sin(a) * 0.25, z: Math.sin(a) * 1.24 }});
          ring2.push({{ x: Math.cos(a) * 1.42, y: Math.sin(a) * 1.15 * 0.55, z: Math.sin(a) * 1.2 }});
        }}

        let rotY = 0, rotX = 0.28;
        let velY = 0.006 + riskNorm * 0.015;
        let dragging = false, lastX = 0, lastY = 0;

        const stage = document.getElementById('stage');
        stage.addEventListener('pointerdown', e => {{
          dragging = true; lastX = e.clientX; lastY = e.clientY;
        }});
        window.addEventListener('pointerup', () => dragging = false);
        window.addEventListener('pointermove', e => {{
          if (!dragging) return;
          const dx = e.clientX - lastX;
          const dy = e.clientY - lastY;
          rotY += dx * 0.008;
          rotX = Math.max(-1.2, Math.min(1.2, rotX + dy * 0.008));
          lastX = e.clientX; lastY = e.clientY;
        }});

        function project(p, rx, ry) {{
          const cy = Math.cos(ry), sy = Math.sin(ry);
          const x1 = p.x * cy - p.z * sy;
          const z1 = p.x * sy + p.z * cy;
          const cx = Math.cos(rx), sx = Math.sin(rx);
          const y2 = p.y * cx - z1 * sx;
          const z2 = p.y * sx + z1 * cx;
          const fov = 3.4;
          const scale = fov / (fov + z2 + 1.0);
          return {{ sx: CX + x1 * R * scale, sy: CY + y2 * R * scale, z: z2, s: scale }};
        }}

        function drawRing(ring, rx, ry, stroke) {{
          ctx.beginPath();
          for (let i = 0; i < ring.length; i++) {{
            const pr = project(ring[i], rx, ry);
            if (i === 0) ctx.moveTo(pr.sx, pr.sy);
            else ctx.lineTo(pr.sx, pr.sy);
          }}
          ctx.closePath();
          ctx.strokeStyle = stroke;
          ctx.lineWidth = 2.0;
          ctx.stroke();
        }}

        function frame(now) {{
          ctx.clearRect(0, 0, W, H);
          if (!dragging) rotY += velY;

          const t = now * 0.002;
          const pulseScale = 1 + Math.sin(t * (1.2 + riskNorm * 2.2)) * 0.035;

          // Inner glowing core
          const grd = ctx.createRadialGradient(CX, CY, 12, CX, CY, 145 * pulseScale);
          grd.addColorStop(0, 'rgba({rgb}, 0.42)');
          grd.addColorStop(0.55, 'rgba({rgb}, 0.12)');
          grd.addColorStop(1, 'rgba({rgb}, 0)');
          ctx.fillStyle = grd;
          ctx.beginPath();
          ctx.arc(CX, CY, 145 * pulseScale, 0, Math.PI * 2);
          ctx.fill();

          // Orbital rings
          drawRing(ring1, rotX + 0.35, -rotY * 1.15, 'rgba(216,177,104,0.42)');
          drawRing(ring2, -rotX * 0.7 + 0.85, rotY * 0.75, 'rgba({rgb},0.32)');

          // Projected lattice nodes sorted back-to-front
          const proj = points.map(p => project(p, rotX, rotY)).sort((a, b) => b.z - a.z);
          for (let i = 0; i < proj.length; i++) {{
            const pr = proj[i];
            const depth = (1 - (pr.z + 1) / 2);
            const alpha = 0.16 + depth * 0.84;
            const size = 1.6 + depth * 3.8;
            ctx.beginPath();
            ctx.arc(pr.sx, pr.sy, size, 0, Math.PI * 2);
            ctx.fillStyle = (i % 7 === 0)
              ? `rgba(216,177,104,${{alpha.toFixed(2)}})`
              : `rgba({rgb},${{alpha.toFixed(2)}})`;
            ctx.fill();
          }}

          // Subtle connecting web lines near front
          ctx.lineWidth = 0.9;
          for (let i = 0; i < proj.length; i += 4) {{
            for (let j = i + 4; j < proj.length; j += 12) {{
              const a = proj[i], b = proj[j];
              const d = Math.hypot(a.sx - b.sx, a.sy - b.sy);
              if (d < 58 && a.z < 0.25 && b.z < 0.25) {{
                ctx.strokeStyle = `rgba({rgb},${{(0.22 * (1 - d / 58)).toFixed(2)}})`;
                ctx.beginPath();
                ctx.moveTo(a.sx, a.sy);
                ctx.lineTo(b.sx, b.sy);
                ctx.stroke();
              }}
            }}
          }}

          requestAnimationFrame(frame);
        }}
        requestAnimationFrame(frame);
      </script>
    </body>
    </html>
    """
    components.html(html, height=312)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _apply_persona(name: str):
    for k, v in PERSONAS[name].items():
        st.session_state[f"inp_{k}"] = v


def _init_inputs():
    for k, v in PERSONAS["German Saver"].items():
        if f"inp_{k}" not in st.session_state:
            st.session_state[f"inp_{k}"] = v


def _render_shap_bars(drivers: list[dict]):
    if not drivers:
        st.caption("Local attribution unavailable.")
        return
    max_abs = max(abs(d["shap_value"]) for d in drivers) or 1.0
    html = [
        f'<div style="display:flex;justify-content:space-between;font-family:\'JetBrains Mono\',monospace;'
        f'font-size:0.66rem;color:{MUTED};margin-bottom:0.5rem;">'
        f'<span>FACTOR</span><span>← RETAIN &nbsp;|&nbsp; CHURN →</span><span>LOG-ODDS</span></div>'
    ]
    for idx, d in enumerate(drivers):
        label = FRIENDLY_NAMES.get(d["feature"], d["feature"])
        val = d["shap_value"]
        w = min(abs(val) / max_abs * 48.0, 48.0)
        delay = idx * 55
        if val >= 0:
            bar = f'<div class="shap-fill-pos" style="width:{w:.1f}%;animation-delay:{delay}ms"></div>'
            num = f'<span class="shap-num" style="color:{CORAL}">+{val:.3f}</span>'
        else:
            bar = f'<div class="shap-fill-neg" style="width:{w:.1f}%;animation-delay:{delay}ms"></div>'
            num = f'<span class="shap-num" style="color:{TEAL}">{val:.3f}</span>'
        html.append(
            f'<div class="shap-item"><span class="shap-name" title="{d["feature"]}">{label}</span>'
            f'<div class="shap-rail"><div class="shap-mid"></div>{bar}</div>{num}</div>'
        )
    st.markdown("".join(html), unsafe_allow_html=True)


def _style_dark_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#253244")
    ax.spines["bottom"].set_color("#253244")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(axis="y", color="#1E293B", linewidth=0.8, linestyle="--")


# ---------------------------------------------------------------------------
# Load data & render cinematic masthead
# ---------------------------------------------------------------------------
summary = load_summary()
meta = summary["metadata"]
eda = load_eda()
opt_t = float(meta["optimal_f1_threshold"])

st.markdown(
    f"""
    <div class="hero-bar">
        <div>
            <div class="brand-eyebrow"><span class="live-dot"></span>AURELIA · QUANTITATIVE RISK ENGINE</div>
            <div class="brand-title">Bank Churn Intelligence</div>
            <div class="brand-sub">European retail portfolio ({eda['n_rows']:,} accounts) · calibrated probabilities &amp; live TreeSHAP</div>
        </div>
        <div class="hero-stats">
            <div class="h-stat">
                <div class="h-stat-lbl">Champion</div>
                <div class="h-stat-val">{meta['best_model_name']}</div>
            </div>
            <div class="h-stat">
                <div class="h-stat-lbl">ROC-AUC</div>
                <div class="h-stat-val" style="color:{GOLD};">{meta['best_model_metrics_default']['roc_auc']:.4f}</div>
            </div>
            <div class="h-stat">
                <div class="h-stat-lbl">Opt. Cut</div>
                <div class="h-stat-val" style="color:{TEAL};">{opt_t:.2f}</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

view = st.radio(
    "View",
    ["Risk Desk", "Portfolio", "Drivers", "Model Ledger"],
    horizontal=True,
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# VIEW 1: RISK DESK (3D Interactive Risk Core + Live What-If Bridge)
# ---------------------------------------------------------------------------
if view == "Risk Desk":
    _init_inputs()

    pcols = st.columns([1.2, 1, 1, 1, 1.5])
    with pcols[0]:
        st.markdown(f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.7rem;color:{MUTED};padding-top:0.52rem;text-transform:uppercase;letter-spacing:0.1em;">Personas</div>', unsafe_allow_html=True)
    for col, pname in zip(pcols[1:4], PERSONAS.keys()):
        with col:
            st.button(pname, key=f"btn_{pname}", on_click=_apply_persona, args=(pname,), width="stretch")
    with pcols[4]:
        threshold = st.slider("Alert threshold", 0.10, 0.80, opt_t, 0.02, label_visibility="collapsed")
        st.markdown(f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.66rem;color:{GOLD};text-align:right;margin-top:-0.5rem;">ALERT THRESHOLD: {threshold:.0%}</div>', unsafe_allow_html=True)

    left, right = st.columns([1.0, 1.22], gap="large")

    with left:
        st.markdown('<div class="vault-card"><div class="kicker">01 · Profile Inputs</div><div class="card-title">Customer Parameters</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            geo = st.selectbox("Region", VALID_GEOGRAPHIES, key="inp_Geography")
            age = st.number_input("Age", min_value=18, max_value=95, step=1, key="inp_Age")
            tenure = st.slider("Tenure (yrs)", 0, 10, key="inp_Tenure")
            credit_score = st.slider("Credit score", 350, 850, key="inp_CreditScore")
        with c2:
            gender = st.selectbox("Gender", VALID_GENDERS, key="inp_Gender")
            num_products = st.selectbox("Products held", [1, 2, 3, 4], key="inp_NumOfProducts")
            balance = st.number_input("Balance (EUR)", min_value=0.0, max_value=300000.0, step=2500.0, format="%.0f", key="inp_Balance")
            salary = st.number_input("Salary (EUR)", min_value=0.0, max_value=250000.0, step=2500.0, format="%.0f", key="inp_EstimatedSalary")

        t1, t2 = st.columns(2)
        with t1:
            is_active = st.toggle("Active member", value=bool(st.session_state["inp_IsActiveMember"]), key="tog_act")
            st.session_state["inp_IsActiveMember"] = int(is_active)
        with t2:
            has_card = st.toggle("Credit card", value=bool(st.session_state["inp_HasCrCard"]), key="tog_crd")
            st.session_state["inp_HasCrCard"] = int(has_card)
        st.markdown("</div>", unsafe_allow_html=True)

        profile = {
            "CreditScore": credit_score,
            "Geography": geo,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": int(has_card),
            "IsActiveMember": int(is_active),
            "EstimatedSalary": salary,
        }

        # Live What-If Intervention Bridge
        st.markdown('<div class="vault-card"><div class="kicker">02 · Counterfactual</div><div class="card-title">What-If Retention Bridge</div>', unsafe_allow_html=True)
        w1, w2, w3 = st.columns(3)
        with w1:
            sim_active = st.selectbox("Target activity", [0, 1], index=1, format_func=lambda v: "Active" if v == 1 else "Inactive", key="sim_act")
        with w2:
            sim_products = st.selectbox("Target products", [1, 2, 3, 4], index=1, key="sim_prod")
        with w3:
            sim_bal_delta = st.number_input("Δ Balance (€)", -100000.0, 150000.0, 0.0, 5000.0, format="%.0f", key="sim_bd")

        overrides = {
            "IsActiveMember": int(sim_active),
            "NumOfProducts": int(sim_products),
            "Balance": max(0.0, float(balance) + float(sim_bal_delta)),
        }
        sim = simulate_what_if(profile, overrides, threshold=threshold)
        dpp = sim["probability_delta_pct_pts"]
        dcol = TEAL if dpp < 0 else (CORAL if dpp > 0 else MUTED)
        sign = "+" if dpp > 0 else ""

        st.markdown(
            f"""
            <div class="bridge-box">
                <div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;color:{MUTED};text-transform:uppercase;letter-spacing:0.1em;">Baseline &rarr; Scenario</div>
                    <div style="font-family:'Syne',sans-serif;font-size:1.55rem;font-weight:700;color:#FFFFFF;font-variant-numeric:tabular-nums;">
                        {sim['baseline']['churn_probability_pct']:.1f}% <span style="color:{GOLD};">&rarr;</span> <span style="color:{dcol};">{sim['scenario']['churn_probability_pct']:.1f}%</span>
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:1.15rem;font-weight:700;color:{dcol};">{sign}{dpp:.1f} pp</div>
                    <div style="font-size:0.74rem;color:{MUTED};">{sim['risk_tier_change']}</div>
                </div>
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        res = score_customer(profile, threshold=threshold, include_explanation=True, top_k_drivers=7)
        render_3d_risk_core(
            prob_pct=res["churn_probability_pct"],
            tier=res["risk_tier"],
            threshold_pct=threshold * 100.0,
            flag=res["churn_flag"],
            model_name=res["model_name"],
        )

        st.markdown(
            f'<div class="action-strip"><strong style="color:{GOLD};">NEXT ACTION · </strong>{res["recommended_action"]}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="vault-card" style="margin-top:0.9rem;"><div class="kicker">03 · Attribution</div><div class="card-title">Live TreeSHAP Force Breakdown</div>', unsafe_allow_html=True)
        _render_shap_bars(res["local_explanation"]["drivers"])
        st.caption(f"{res['local_explanation']['method']} · Base log-odds: {res['local_explanation']['base_value_log_odds']:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# VIEW 2: PORTFOLIO
# ---------------------------------------------------------------------------
elif view == "Portfolio":
    dist = get_probability_distribution(bins=26)
    preds = load_test_predictions()
    tier_counts = dist["risk_tier_counts"]
    actual_by_tier = dist["actual_churn_by_tier"]

    st.markdown(
        f"""
        <div class="kpi-deck">
            <div class="kpi-3d">
                <div class="kpi-3d-lbl">Portfolio Churn</div>
                <div class="kpi-3d-val" style="color:{GOLD};">{eda['churn_rate']:.1%}</div>
                <div class="kpi-3d-sub">{eda['churn_counts']['1']:,} / {eda['n_rows']:,} accounts</div>
            </div>
            <div class="kpi-3d">
                <div class="kpi-3d-lbl">Churned Avg Bal.</div>
                <div class="kpi-3d-val">€{eda['mean_balance_churned']:,.0f}</div>
                <div class="kpi-3d-sub">vs €{eda['mean_balance_retained']:,.0f} retained</div>
            </div>
            <div class="kpi-3d">
                <div class="kpi-3d-lbl">High-Risk Cohort</div>
                <div class="kpi-3d-val" style="color:{CORAL};">{tier_counts.get('High', 0)}</div>
                <div class="kpi-3d-sub">{actual_by_tier.get('High', 0):.1%} actual churn</div>
            </div>
            <div class="kpi-3d">
                <div class="kpi-3d-lbl">Low-Risk Cohort</div>
                <div class="kpi-3d-val" style="color:{TEAL};">{tier_counts.get('Low', 0)}</div>
                <div class="kpi-3d-sub">{actual_by_tier.get('Low', 0):.1%} actual churn</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cl, cr = st.columns([1.35, 1], gap="large")
    with cl:
        st.markdown('<div class="vault-card"><div class="kicker">Distribution</div><div class="card-title">Hold-Out Probability Spectrum</div>', unsafe_allow_html=True)
        counts = np.array(dist["histogram"]["counts"])
        edges = np.array(dist["histogram"]["bin_edges"])
        centers = 0.5 * (edges[:-1] + edges[1:])
        colors = [TEAL if c < 0.30 else (AMBER if c < 0.60 else CORAL) for c in centers]

        fig, ax = plt.subplots(figsize=(7.6, 3.6), facecolor=SURFACE)
        ax.bar(centers, counts, width=(edges[1] - edges[0]) * 0.86, color=colors, alpha=0.9, edgecolor="none")
        ax.axvline(opt_t, color=GOLD, linestyle="--", linewidth=1.6, label=f"Optimal F1 ({opt_t:.2f})")
        ax.axvline(0.50, color="#94A3B8", linestyle=":", linewidth=1.2, label="Default (0.50)")
        ax.set_xlabel("Predicted churn probability")
        ax.set_ylabel("Customers")
        leg = ax.legend(frameon=False, fontsize=8.5)
        for txt in leg.get_texts():
            txt.set_color(TEXT)
        _style_dark_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with cr:
        st.markdown('<div class="vault-card"><div class="kicker">Calibration</div><div class="card-title">Realized Churn by Risk Tier</div>', unsafe_allow_html=True)
        rows = [
            {
                "Tier": t,
                "Band": {"Low": "0–30%", "Medium": "30–60%", "High": "60–100%"}[t],
                "Accounts": tier_counts.get(t, 0),
                "Actual Churn": f"{actual_by_tier.get(t, 0.0):.1%}",
            }
            for t in ["Low", "Medium", "High"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Mean risk: {dist['mean_probability']:.1%} · Median: {dist['median_probability']:.1%} · 90th pct: {dist['p90_probability']:.1%}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="vault-card"><div class="kicker">Policy Lever</div><div class="card-title">Live Threshold Tradeoff Explorer</div>', unsafe_allow_html=True)
    thresh_df = pd.DataFrame(summary["threshold_analysis"])
    sel_t = st.slider("Operating alert threshold", 0.10, 0.90, opt_t, 0.02, key="p_t")
    r = thresh_df.iloc[(thresh_df["threshold"] - sel_t).abs().argsort()[:1]].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{r['precision']:.1%}")
    m2.metric("Recall", f"{r['recall']:.1%}")
    m3.metric("False Alarms (FP)", f"{int(r['fp'])}", f"FPR {r['false_positive_rate']:.1%}", delta_color="inverse")
    m4.metric("F1-Score", f"{r['f1_score']:.3f}", f"{int(r['tp'])} caught / {int(r['fn'])} missed")
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Inspect Top At-Risk Accounts", expanded=False):
        f1, f2 = st.columns(2)
        with f1:
            gf = st.multiselect("Regions", VALID_GEOGRAPHIES, default=VALID_GEOGRAPHIES)
        with f2:
            tf = st.multiselect("Risk tiers", ["Low", "Medium", "High"], default=["High", "Medium"])
        sub = preds[preds["Geography"].isin(gf) & preds["RiskTier"].isin(tf)].sort_values("ChurnProbability", ascending=False).head(50)
        st.dataframe(sub[["Geography", "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "IsActiveMember", "ChurnProbability", "RiskTier", "ActualExited"]], hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# VIEW 3: DRIVERS
# ---------------------------------------------------------------------------
elif view == "Drivers":
    imp_df = pd.DataFrame(load_importance())
    imp_df["label"] = imp_df["feature"].map(lambda x: FRIENDLY_NAMES.get(x, x))

    dl, dr = st.columns([1.05, 1.15], gap="large")
    with dl:
        st.markdown('<div class="vault-card"><div class="kicker">Global Attribution</div><div class="card-title">Top 12 Drivers (Mean |SHAP|)</div>', unsafe_allow_html=True)
        top = imp_df.head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor=SURFACE)
        bars = ax.barh(top["label"], top["mean_abs_shap"], color=GOLD, alpha=0.92, height=0.66)
        for bar, val in zip(bars, top["mean_abs_shap"]):
            ax.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlabel("Mean |SHAP| impact on log-odds")
        _style_dark_ax(ax)
        ax.grid(axis="x", color="#1E293B", linewidth=0.8, linestyle="--")
        ax.grid(axis="y", visible=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with dr:
        st.markdown('<div class="vault-card"><div class="kicker">Marginal Response</div><div class="card-title">Interactive Partial Dependence</div>', unsafe_allow_html=True)
        pdp_curves = summary["explainability"]["pdp_curves"]
        pfeat = st.selectbox("Inspect feature", list(pdp_curves.keys()), format_func=lambda x: FRIENDLY_NAMES.get(x, x))
        curve = pdp_curves[pfeat]
        xs = curve["values"]
        ys = [v * 100 for v in curve["mean_churn_probability"]]
        fig, ax = plt.subplots(figsize=(6.8, 3.85), facecolor=SURFACE)
        if len(xs) <= 4:
            ax.bar([str(int(x)) for x in xs], ys, color=[GOLD, TEAL, CORAL, CORAL][: len(xs)], width=0.5, alpha=0.9)
            for i, yv in enumerate(ys):
                ax.text(i, yv + 1.8, f"{yv:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=TEXT)
        else:
            ax.plot(xs, ys, color=TEAL, linewidth=2.6)
            ax.fill_between(xs, ys, color=TEAL, alpha=0.14)
        ax.set_xlabel(FRIENDLY_NAMES.get(pfeat, pfeat))
        ax.set_ylabel("Avg churn probability (%)")
        _style_dark_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    beeswarm_path = FIGURES_DIR / "shap_beeswarm.png"
    if beeswarm_path.exists():
        st.markdown('<div class="vault-card"><div class="kicker">Direction & Spread</div><div class="card-title">Cohort SHAP Beeswarm Reference</div>', unsafe_allow_html=True)
        st.image(str(beeswarm_path), width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# VIEW 4: MODEL LEDGER
# ---------------------------------------------------------------------------
else:
    st.markdown('<div class="vault-card"><div class="kicker">Benchmarking</div><div class="card-title">5-Model Evaluation Matrix (5-Fold CV & Hold-Out)</div>', unsafe_allow_html=True)
    comp = pd.DataFrame(summary["model_comparison"])
    tbl = comp[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "roc_auc", "pr_auc", "precision", "recall", "f1_score", "brier_score", "false_positive_rate"]].copy()
    tbl.columns = ["Model", "CV AUC", "CV Std", "Test AUC", "PR-AUC", "Precision", "Recall", "F1", "Brier", "FPR"]
    st.dataframe(tbl, hide_index=True, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        p = FIGURES_DIR / "model_roc_pr_curves.png"
        if p.exists():
            st.markdown('<div class="vault-card"><div class="kicker">Discrimination</div><div class="card-title">ROC & Precision-Recall Curves</div>', unsafe_allow_html=True)
            st.image(str(p), width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        p = FIGURES_DIR / "best_model_threshold_cm.png"
        if p.exists():
            st.markdown('<div class="vault-card"><div class="kicker">Calibration</div><div class="card-title">Threshold Sweep & Confusion Matrix</div>', unsafe_allow_html=True)
            st.image(str(p), width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="vault-card"><div class="kicker">Governance</div><div class="card-title">Transparency & Compliance Notes</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        - **Identifier Hygiene:** `CustomerId`, `Surname`, and constant `Year=2025` are excluded before training.
        - **Leakage Control:** Imputation, feature engineering, encoding, and scaling run strictly inside scikit-learn `Pipeline`s fit on `n = {meta['n_train']:,}` training rows.
        - **Attribution Engine:** {summary['explainability']['shap_method']}.
        - **Beneficial-Use Policy:** Demographic signals (`Age`, `Gender_Female`, `Geography_Germany`) are restricted to **supportive retention offers** with periodic slice audits.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)
