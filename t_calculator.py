import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

st.set_page_config(
    page_title="T Calculator",
    page_icon="📈",
    layout="centered"
)

# Custom CSS matching the classic StatCrunch-style appearance
st.markdown(
    """
    <style>
    .block-container {
        max-width: 680px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .calc-title {
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 1.45rem;
        font-weight: bold;
        color: #333333;
        margin-bottom: 0.75rem;
    }
    .inline-label {
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 1.15rem;
        font-weight: bold;
        color: #333333;
        padding-top: 0.35rem;
        text-align: right;
    }
    .math-text {
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 1.2rem;
        color: #111111;
        padding-top: 0.3rem;
        text-align: center;
    }
    /* Teal Compute button */
    div.stButton > button[kind="primary"] {
        background-color: #007799;
        border-color: #006680;
        color: white;
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 1.15rem;
        padding: 0.35rem 2.2rem;
        border-radius: 4px;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #005f7a;
        border-color: #004d63;
        color: white;
    }
    /* Segmented control tabs */
    div[data-baseweb="button-group"] button {
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 1.05rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Title
st.markdown('<div class="calc-title">T Calculator</div>', unsafe_allow_html=True)

# Top Mode Switcher: Standard vs Between
mode_col, _ = st.columns([2.2, 3])
with mode_col:
    calc_mode = st.segmented_control(
        "Mode",
        options=["Standard", "Between"],
        default="Standard",
        label_visibility="collapsed",
    )
if calc_mode is None:
    calc_mode = "Standard"

# Initialize session state
if "df" not in st.session_state:
    st.session_state.df = 10
if "inequality" not in st.session_state:
    st.session_state.inequality = "≤"
if "t_val" not in st.session_state:
    st.session_state.t_val = 0.0000
if "t_low" not in st.session_state:
    st.session_state.t_low = -1.0000
if "t_high" not in st.session_state:
    st.session_state.t_high = 1.0000
if "prob" not in st.session_state:
    st.session_state.prob = 0.5000
if "last_edited" not in st.session_state:
    st.session_state.last_edited = "t"  # "t" computes prob from t; "p" computes t from prob


def mark_t_edited():
    st.session_state.last_edited = "t"


def mark_p_edited():
    st.session_state.last_edited = "p"


# Perform Calculation
df = max(int(st.session_state.df), 1)

if calc_mode == "Standard":
    if st.session_state.last_edited == "p":
        p_clamped = float(np.clip(st.session_state.prob, 0.0001, 0.9999))
        st.session_state.prob = round(p_clamped, 4)
        if st.session_state.inequality == "≤":
            st.session_state.t_val = round(float(t.ppf(p_clamped, df=df)), 4)
        else:
            st.session_state.t_val = round(float(t.isf(p_clamped, df=df)), 4)
    else:
        if st.session_state.inequality == "≤":
            p_calc = t.cdf(st.session_state.t_val, df=df)
        else:
            p_calc = t.sf(st.session_state.t_val, df=df)
        st.session_state.prob = round(float(p_calc), 4)
else:
    if st.session_state.last_edited == "p":
        p_clamped = float(np.clip(st.session_state.prob, 0.0001, 0.9999))
        st.session_state.prob = round(p_clamped, 4)
        t_crit = t.ppf((1.0 + p_clamped) / 2.0, df=df)
        st.session_state.t_low = round(float(-t_crit), 4)
        st.session_state.t_high = round(float(t_crit), 4)
    else:
        a = min(st.session_state.t_low, st.session_state.t_high)
        b = max(st.session_state.t_low, st.session_state.t_high)
        p_calc = t.cdf(b, df=df) - t.cdf(a, df=df)
        st.session_state.prob = round(float(p_calc), 4)

# --- Plot Section (StatCrunch-style classic axes & crimson red fill) ---
# Expand horizontal range smoothly if df is very small or a critical t-value extends past ±3.5
base_bound = 3.5 if df >= 5 else 4.5
if calc_mode == "Standard":
    bound = max(base_bound, abs(st.session_state.t_val) + 0.6)
else:
    bound = max(base_bound, abs(st.session_state.t_low) + 0.6, abs(st.session_state.t_high) + 0.6)
bound = min(bound, 12.0)

x_min, x_max = -bound, bound
xx = np.linspace(x_min, x_max, 1200)
yy = t.pdf(xx, df=df)
y_max = t.pdf(0, df=df)

fig, ax = plt.subplots(figsize=(6.2, 4), dpi=120)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Curve line
ax.plot(xx, yy, color="black", linewidth=1.3)

# Shaded region in deep red (#c40000)
if calc_mode == "Standard":
    if st.session_state.inequality == "≤":
        mask = xx <= st.session_state.t_val
    else:
        mask = xx >= st.session_state.t_val
else:
    a = min(st.session_state.t_low, st.session_state.t_high)
    b = max(st.session_state.t_low, st.session_state.t_high)
    mask = (xx >= a) & (xx <= b)

ax.fill_between(xx[mask], yy[mask], color="#c40000", alpha=1.0)

# Configure classic left y-axis at x_min and bottom x-axis at y=0
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_position(("data", x_min))
ax.spines["bottom"].set_position(("data", 0))
ax.spines["left"].set_linewidth(1.0)
ax.spines["bottom"].set_linewidth(1.0)

# Cross ticks styling
ax.tick_params(axis="x", direction="inout", length=6, width=1, pad=6, labelsize=11)
for label in ax.get_xticklabels():
    label.set_fontfamily("serif")

ax.set_ylim(-0.015 * y_max, y_max * 1.08)
ax.set_xlim(x_min - 0.12, x_max + 0.12)
ax.tick_params(axis="y", direction="inout", length=6, width=1, labelsize=11)
for label in ax.get_yticklabels():
    label.set_fontfamily("serif")

# Axis labels placed at top of y-axis and bottom center of x-axis
ax.text(
    x_min,
    y_max * 1.07,
    "f(t)",
    fontsize=12,
    family="serif",
    ha="center",
    va="bottom",
)
ax.set_xlabel("t", fontsize=12, family="serif", labelpad=6)

plt.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# --- Controls Section Below Graph ---
# Row 1: Degrees of Freedom (DF)
c_sp1, c_dflbl, c_dfinp, c_sp2 = st.columns([1.8, 1.0, 1.4, 1.8])
with c_dflbl:
    st.markdown('<div class="inline-label">DF:</div>', unsafe_allow_html=True)
with c_dfinp:
    st.number_input(
        "DF",
        key="df",
        min_value=1,
        step=1,
        format="%d",
        label_visibility="collapsed",
    )

# Row 2: Probability Equation Bar
if calc_mode == "Standard":
    e1, e2, e3, e4, e5, e6, e7 = st.columns([0.8, 0.7, 1.0, 1.7, 0.5, 1.7, 0.8])
    with e2:
        st.markdown('<div class="math-text">P( T</div>', unsafe_allow_html=True)
    with e3:
        st.selectbox(
            "Inequality",
            options=["≤", "≥"],
            key="inequality",
            on_change=mark_t_edited,
            label_visibility="collapsed",
        )
    with e4:
        st.number_input(
            "t value",
            key="t_val",
            step=0.1000,
            format="%.4f",
            on_change=mark_t_edited,
            label_visibility="collapsed",
        )
    with e5:
        st.markdown('<div class="math-text">) =</div>', unsafe_allow_html=True)
    with e6:
        st.number_input(
            "Probability",
            key="prob",
            min_value=0.0000,
            max_value=1.0000,
            step=0.0100,
            format="%.4f",
            on_change=mark_p_edited,
            label_visibility="collapsed",
        )
else:
    e1, e2, e3, e4, e5, e6, e7, e8 = st.columns([0.3, 0.6, 1.5, 0.9, 1.5, 0.5, 1.5, 0.3])
    with e2:
        st.markdown('<div class="math-text">P(</div>', unsafe_allow_html=True)
    with e3:
        st.number_input(
            "Lower t",
            key="t_low",
            step=0.1000,
            format="%.4f",
            on_change=mark_t_edited,
            label_visibility="collapsed",
        )
    with e4:
        st.markdown('<div class="math-text">≤ T ≤</div>', unsafe_allow_html=True)
    with e5:
        st.number_input(
            "Upper t",
            key="t_high",
            step=0.1000,
            format="%.4f",
            on_change=mark_t_edited,
            label_visibility="collapsed",
        )
    with e6:
        st.markdown('<div class="math-text">) =</div>', unsafe_allow_html=True)
    with e7:
        st.number_input(
            "Probability",
            key="prob",
            min_value=0.0000,
            max_value=1.0000,
            step=0.0100,
            format="%.4f",
            on_change=mark_p_edited,
            label_visibility="collapsed",
        )

# Row 3: Centered Compute Button
b1, b2, b3 = st.columns([2.2, 1.6, 2.2])
with b2:
    st.button("Compute", type="primary", use_container_width=True)

st.divider()
st.caption(
    "For a continuous Student's t random variable, P(T = t) = 0. "
    "Therefore, P(T < t) and P(T ≤ t) are equal.\n\n "
    "Copyright © Dr. Sharif Mahmood. Please report if you find any issues (smahmood1@uca.edu)."
)