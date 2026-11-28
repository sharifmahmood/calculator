import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

st.set_page_config(
    page_title="Normal Calculator",
    page_icon="📈",
    layout="centered"
)

# Custom CSS to match the clean, classic StatCrunch-style appearance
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
        font-size: 1.5rem;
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
        font-size: 1.25rem;
        color: #111111;
        padding-top: 0.3rem;
        text-align: center;
    }
    /* Style the primary button like the teal Compute button */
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
    /* Style segmented control tabs */
    div[data-baseweb="button-group"] button {
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 1.05rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Title
st.markdown('<div class="calc-title">Normal Calculator</div>', unsafe_allow_html=True)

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

# Initialize session state so values update cleanly when inputs or Compute are triggered
if "mu" not in st.session_state:
    st.session_state.mu = 0.00
if "sigma" not in st.session_state:
    st.session_state.sigma = 1.00
if "inequality" not in st.session_state:
    st.session_state.inequality = "≤"
if "x_val" not in st.session_state:
    st.session_state.x_val = 0.0000
if "x_low" not in st.session_state:
    st.session_state.x_low = -1.0000
if "x_high" not in st.session_state:
    st.session_state.x_high = 1.0000
if "prob" not in st.session_state:
    st.session_state.prob = 0.5000
if "last_edited" not in st.session_state:
    st.session_state.last_edited = "x"  # "x" means compute prob from X; "p" means compute X from prob


def mark_x_edited():
    st.session_state.last_edited = "x"


def mark_p_edited():
    st.session_state.last_edited = "p"


# Perform Calculation
mu = float(st.session_state.mu)
sigma = max(float(st.session_state.sigma), 0.01)

if calc_mode == "Standard":
    if st.session_state.last_edited == "p":
        p_clamped = float(np.clip(st.session_state.prob, 0.0001, 0.9999))
        st.session_state.prob = round(p_clamped, 4)
        if st.session_state.inequality == "≤":
            st.session_state.x_val = round(float(norm.ppf(p_clamped, loc=mu, scale=sigma)), 4)
        else:
            st.session_state.x_val = round(float(norm.isf(p_clamped, loc=mu, scale=sigma)), 4)
    else:
        if st.session_state.inequality == "≤":
            p_calc = norm.cdf(st.session_state.x_val, loc=mu, scale=sigma)
        else:
            p_calc = norm.sf(st.session_state.x_val, loc=mu, scale=sigma)
        st.session_state.prob = round(float(p_calc), 4)
else:
    if st.session_state.last_edited == "p":
        p_clamped = float(np.clip(st.session_state.prob, 0.0001, 0.9999))
        st.session_state.prob = round(p_clamped, 4)
        z_crit = norm.ppf((1.0 + p_clamped) / 2.0)
        st.session_state.x_low = round(float(mu - z_crit * sigma), 4)
        st.session_state.x_high = round(float(mu + z_crit * sigma), 4)
    else:
        a = min(st.session_state.x_low, st.session_state.x_high)
        b = max(st.session_state.x_low, st.session_state.x_high)
        p_calc = norm.cdf(b, loc=mu, scale=sigma) - norm.cdf(a, loc=mu, scale=sigma)
        st.session_state.prob = round(float(p_calc), 4)

# --- Plot Section (StatCrunch-style classic axes & crimson red fill) ---
x_min = mu - 3.2 * sigma
x_max = mu + 3.2 * sigma
xx = np.linspace(x_min, x_max, 1200)
yy = norm.pdf(xx, loc=mu, scale=sigma)
y_max = norm.pdf(mu, loc=mu, scale=sigma)

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Curve line
ax.plot(xx, yy, color="black", linewidth=1.3)

# Shaded region in deep red (#c40000)
if calc_mode == "Standard":
    if st.session_state.inequality == "≤":
        mask = xx <= st.session_state.x_val
    else:
        mask = xx >= st.session_state.x_val
else:
    a = min(st.session_state.x_low, st.session_state.x_high)
    b = max(st.session_state.x_low, st.session_state.x_high)
    mask = (xx >= a) & (xx <= b)

ax.fill_between(xx[mask], yy[mask], color="#c40000", alpha=1.0)

# Configure classic left y-axis at x_min and bottom x-axis at y=0
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_position(("data", x_min))
ax.spines["bottom"].set_position(("data", 0))
ax.spines["left"].set_linewidth(1.0)
ax.spines["bottom"].set_linewidth(1.0)

# Ticks styling (cross ticks like the screenshot)
xticks = [mu + k * sigma for k in range(-3, 4)]
ax.set_xticks(xticks)
ax.set_xticklabels([f"{val:.2f}".rstrip("0").rstrip(".") for val in xticks], fontsize=11, family="serif")
ax.tick_params(axis="x", direction="inout", length=6, width=1, pad=6)

ax.set_ylim(-0.015 * y_max, y_max * 1.08)
ax.set_xlim(x_min - 0.12 * sigma, x_max + 0.12 * sigma)
ax.tick_params(axis="y", direction="inout", length=6, width=1, labelsize=11)
for label in ax.get_yticklabels():
    label.set_fontfamily("serif")

# Axis labels placed at top of y-axis and bottom center of x-axis
ax.text(
    x_min,
    y_max * 1.07,
    "f(x)",
    fontsize=12,
    family="serif",
    ha="center",
    va="bottom",
)
ax.set_xlabel("x", fontsize=12, family="serif", labelpad=6)

plt.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# --- Controls Section Below Graph ---
# Row 1: Mean and Std. Dev. (2 decimal digits)
c_sp1, c_mlbl, c_minp, c_slbl, c_sinp, c_sp2 = st.columns([0.6, 1.1, 1.4, 1.3, 1.4, 0.6])
with c_mlbl:
    st.markdown('<div class="inline-label">Mean:</div>', unsafe_allow_html=True)
with c_minp:
    st.number_input(
        "Mean",
        key="mu",
        step=0.10,
        format="%.2f",
        label_visibility="collapsed",
    )
with c_slbl:
    st.markdown('<div class="inline-label">Std. Dev.:</div>', unsafe_allow_html=True)
with c_sinp:
    st.number_input(
        "Std. Dev.",
        key="sigma",
        min_value=0.01,
        step=0.10,
        format="%.2f",
        label_visibility="collapsed",
    )

# Row 2: Probability Equation Bar
if calc_mode == "Standard":
    e1, e2, e3, e4, e5, e6, e7 = st.columns([0.8, 0.7, 1.0, 1.7, 0.5, 1.7, 0.8])
    with e2:
        st.markdown('<div class="math-text">P( X</div>', unsafe_allow_html=True)
    with e3:
        st.selectbox(
            "Inequality",
            options=["≤", "≥"],
            key="inequality",
            on_change=mark_x_edited,
            label_visibility="collapsed",
        )
    with e4:
        st.number_input(
            "x value",
            key="x_val",
            step=0.1000,
            format="%.4f",
            on_change=mark_x_edited,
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
            "Lower x",
            key="x_low",
            step=0.1000,
            format="%.4f",
            on_change=mark_x_edited,
            label_visibility="collapsed",
        )
    with e4:
        st.markdown('<div class="math-text">≤ X ≤</div>', unsafe_allow_html=True)
    with e5:
        st.number_input(
            "Upper x",
            key="x_high",
            step=0.1000,
            format="%.4f",
            on_change=mark_x_edited,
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
    "For a continuous normal random variable, P(X = x) = 0. "
    "Therefore, P(X < x) and P(X ≤ x) are equal.\n\n"
    "Copyright © Dr. Sharif Mahmood. Please report if you find any issues (smahmood1@uca.edu)."
)