import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

st.set_page_config(
    page_title="Normal Distribution Probability Calculator",
    page_icon="📈",
    layout="wide"
)

st.title("Normal Distribution Probability Calculator")
st.write(
    "Calculate probabilities from X-values or find a Z-value (and corresponding "
    "X-value) from a given probability."
)

with st.sidebar:
    st.header("Distribution parameters")
    mu = st.number_input("Mean (μ)", value=0.0, step=0.5, format="%.3f")
    sigma = st.number_input(
        "Standard deviation (σ)", min_value=0.0001,
        value=1.0, step=0.1, format="%.3f"
    )
    st.caption("The standard deviation must be greater than zero.")
    st.divider()
    st.header("Calculation")
    mode = st.selectbox(
        "Choose a calculation",
        ["Find probability from X-value(s)", "Find Z-value from probability"]
    )

st.subheader("Enter value(s)")
interval_types = ["Between: P(a < X < b)", "Outside: P(X < a or X > b)"]
inverse_mode = mode == "Find Z-value from probability"

if inverse_mode:
    c1, c2 = st.columns(2)
    with c1:
        p = st.number_input(
            "Given probability (p)", min_value=0.001, max_value=0.999,
            value=0.950, step=0.001, format="%.3f"
        )
    with c2:
        inverse_type = st.selectbox(
            "Probability region",
            [
                "Left tail: P(Z ≤ z) = p",
                "Right tail: P(Z ≥ z) = p",
                "Central: P(-z ≤ Z ≤ z) = p"
            ]
        )
    valid = True
else:
    probability_type = st.selectbox(
        "Probability type",
        [
            "Left tail: P(X < x)",
            "Right tail: P(X > x)",
            "Between: P(a < X < b)",
            "Outside: P(X < a or X > b)",
            "At most: P(X ≤ x)",
            "At least: P(X ≥ x)"
        ]
    )
    if probability_type in interval_types:
        c1, c2 = st.columns(2)
        with c1:
            a = st.number_input(
                "Lower value (a)", value=float(mu - sigma), format="%.3f"
            )
        with c2:
            b = st.number_input(
                "Upper value (b)", value=float(mu + sigma), format="%.3f"
            )
        valid = a < b
        if not valid:
            st.error("The lower value must be less than the upper value.")
    else:
        x_value = st.number_input(
            "Value (x)", value=float(mu), format="%.3f"
        )
        valid = True

if valid:
    if inverse_mode:
        if inverse_type == "Left tail: P(Z ≤ z) = p":
            z_value = norm.ppf(p)
            z_low, z_high = -np.inf, z_value
            region_label = "Left-tail probability"
        elif inverse_type == "Right tail: P(Z ≥ z) = p":
            z_value = norm.isf(p)
            z_low, z_high = z_value, np.inf
            region_label = "Right-tail probability"
        else:
            z_value = norm.ppf((1 + p) / 2)
            z_low, z_high = -z_value, z_value
            region_label = "Central probability"

        probability = p
        x_value = mu + sigma * z_value
        x_low = mu + sigma * z_low if np.isfinite(z_low) else -np.inf
        x_high = mu + sigma * z_high if np.isfinite(z_high) else np.inf
        result_text = f"Target probability = {p:.3f}"
        z_display = z_value

    else:
        if probability_type in [
            "Left tail: P(X < x)", "At most: P(X ≤ x)"
        ]:
            probability = norm.cdf(x_value, loc=mu, scale=sigma)
            low, high = -np.inf, x_value
            result_text = f"P(X ≤ {x_value:.3f})"
        elif probability_type in [
            "Right tail: P(X > x)", "At least: P(X ≥ x)"
        ]:
            probability = norm.sf(x_value, loc=mu, scale=sigma)
            low, high = x_value, np.inf
            result_text = f"P(X ≥ {x_value:.3f})"
        elif probability_type == "Between: P(a < X < b)":
            probability = (
                norm.cdf(b, loc=mu, scale=sigma)
                - norm.cdf(a, loc=mu, scale=sigma)
            )
            low, high = a, b
            result_text = f"P({a:.3f} < X < {b:.3f})"
        else:
            probability = (
                norm.cdf(a, loc=mu, scale=sigma)
                + norm.sf(b, loc=mu, scale=sigma)
            )
            low, high = -np.inf, a
            result_text = f"P(X < {a:.3f} or X > {b:.3f})"

        z_display = (
            (x_value - mu) / sigma
            if probability_type not in interval_types else None
        )
        x_low, x_high = low, high

    # Graph is intentionally displayed before the numerical results.
    st.subheader("Normal distribution graph")
    plot_min = mu - 4.5 * sigma
    plot_max = mu + 4.5 * sigma

    finite_bounds = [v for v in (x_low, x_high) if np.isfinite(v)]
    if finite_bounds:
        plot_min = min(plot_min, min(finite_bounds) - 0.4 * sigma)
        plot_max = max(plot_max, max(finite_bounds) + 0.4 * sigma)

    xx = np.linspace(plot_min, plot_max, 1200)
    yy = norm.pdf(xx, loc=mu, scale=sigma)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(xx, yy, linewidth=2, label="Normal density")
    ax.axvline(
        mu, linestyle="--", linewidth=1.5,
        label=f"Mean μ = {mu:.3f}"
    )

    if not inverse_mode and probability_type == "Outside: P(X < a or X > b)":
        left_mask = xx <= a
        right_mask = xx >= b
        ax.fill_between(xx[left_mask], yy[left_mask], alpha=0.35,
                        label="Probability region")
        ax.fill_between(xx[right_mask], yy[right_mask], alpha=0.35)
        ax.axvline(a, linestyle=":", label=f"a = {a:.3f}")
        ax.axvline(b, linestyle=":", label=f"b = {b:.3f}")
    else:
        if np.isneginf(x_low):
            mask = xx <= x_high
        elif np.isposinf(x_high):
            mask = xx >= x_low
        else:
            mask = (xx >= x_low) & (xx <= x_high)

        ax.fill_between(
            xx[mask], yy[mask], alpha=0.35,
            label=region_label if inverse_mode else "Probability region"
        )
        if np.isfinite(x_low):
            ax.axvline(x_low, linestyle=":", linewidth=1.3)
        if np.isfinite(x_high):
            ax.axvline(x_high, linestyle=":", linewidth=1.3)

    ax.set_title(f"Normal Distribution: μ = {mu:.3f}, σ = {sigma:.3f}")
    ax.set_xlabel("X")
    ax.set_ylabel("Probability density")
    ax.set_xlim(plot_min, plot_max)
    ax.grid(alpha=0.25)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Results")
    r1, r2, r3 = st.columns(3)
    r1.metric("Probability", f"{probability:.3f}")
    r1.caption(f"{probability * 100:.3f}%")
    r2.metric("Z-value" if inverse_mode else "Z-score",
              f"{z_display:.3f}" if z_display is not None else "—")
    r3.metric("Complement", f"{1 - probability:.3f}")

    if inverse_mode:
        st.markdown(f"**Corresponding X-value:** `{x_value:.3f}`")
        if inverse_type == "Central: P(-z ≤ Z ≤ z) = p":
            st.markdown(
                f"**Central Z interval:** `({-z_value:.3f}, {z_value:.3f})`"
            )
            st.markdown(
                f"**Corresponding X interval:** "
                f"`({mu - sigma*z_value:.3f}, {mu + sigma*z_value:.3f})`"
            )
        st.markdown(f"**Inverse calculation:** `z = {z_value:.3f}` for p = `{p:.3f}`")
    else:
        st.markdown(f"**Calculated:** `{result_text} = {probability:.3f}`")

    # with st.expander("Show calculation details"):
    #     st.write(f"Mean: μ = {mu:.3f}")
    #     st.write(f"Standard deviation: σ = {sigma:.3f}")

    #     if inverse_mode:
    #         if inverse_type == "Left tail: P(Z ≤ z) = p":
    #             st.latex(r"z = \\Phi^{-1}(p)")
    #         elif inverse_type == "Right tail: P(Z ≥ z) = p":
    #             st.latex(r"z = \\Phi^{-1}(1-p)")
    #         else:
    #             st.latex(r"z = \\Phi^{-1}\\left(\\frac{1+p}{2}\\right)")
    #         st.write(f"Given probability: p = {p:.3f}")
    #         st.latex(r"x = \\mu + z\\sigma")
    #         st.write(
    #             f"x = {mu:.3f} + ({z_value:.3f})({sigma:.3f}) "
    #             f"= {x_value:.3f}"
    #         )
    #     else:
    #         if z_display is not None:
    #             st.latex(r"z = \\frac{x-\\mu}{\\sigma}")
    #             st.write(
    #                 f"z = ({x_value:.3f} - {mu:.3f}) / {sigma:.3f} "
    #                 f"= {z_display:.3f}"
    #             )
    #         if probability_type == "Between: P(a < X < b)":
    #             st.latex(
    #                 r"P(a<X<b)=\\Phi\\left(\\frac{b-\\mu}{\\sigma}\\right)-"
    #                 r"\\Phi\\left(\\frac{a-\\mu}{\\sigma}\\right)"
    #             )
    #         elif probability_type == "Outside: P(X < a or X > b)":
    #             st.latex(
    #                 r"P(X<a\\ \\mathrm{or}\\ X>b)="
    #                 r"\\Phi\\left(\\frac{a-\\mu}{\\sigma}\\right)+"
    #                 r"1-\\Phi\\left(\\frac{b-\\mu}{\\sigma}\\right)"
    #             )
    #         elif probability_type in [
    #             "Left tail: P(X < x)", "At most: P(X ≤ x)"
    #         ]:
    #             st.latex(r"P(X\\leq x)=\\Phi\\left(\\frac{x-\\mu}{\\sigma}\\right)")
    #         else:
    #             st.latex(r"P(X\\geq x)=1-\\Phi\\left(\\frac{x-\\mu}{\\sigma}\\right)")

st.divider()
st.caption(
    "For a continuous normal random variable, P(X = x) = 0. "
    "Therefore, P(X < x) and P(X ≤ x) are equal.\n \n"
    "Copyright © Dr. Sharif Mahmood. Please report if you find any issues (smahmood1@uca.edu)."
)
