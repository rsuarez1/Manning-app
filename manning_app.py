import streamlit as st
from scipy.optimize import brentq
import numpy as np

st.set_page_config(page_title="Manning Open Channel Flow", page_icon="💧", layout="wide")
st.title("💧 Manning Open Channel Flow Calculator")
st.markdown("Uniform flow — Normal & Critical depth analysis for open channels")

# --- Session state initialisation ---
if 'rc' not in st.session_state:
    st.session_state.rc = 0
if 'results' not in st.session_state:
    st.session_state.results = None

# ─────────────────────────────────────────────
# HYDRAULIC FUNCTIONS
# ─────────────────────────────────────────────
def section_props(channel, y, params):
    """Returns area A, wetted perimeter P, top width T for depth y."""
    if channel == "Rectangular":
        b = params['b']
        A = b * y
        P = b + 2 * y
        T = float(b)
    elif channel == "Trapezoidal":
        b, z = params['b'], params['z']
        A = (b + z * y) * y
        P = b + 2 * y * np.sqrt(1 + z**2)
        T = b + 2 * z * y
    elif channel == "Triangular":
        z = params['z']
        A = z * y**2
        P = 2 * y * np.sqrt(1 + z**2)
        T = 2 * z * y
    elif channel == "Circular":
        D = params['D']
        ratio = min(y / D, 0.9999)
        theta = 2 * np.arccos(1 - 2 * ratio)
        A = (D**2 / 8) * (theta - np.sin(theta))
        P = D * theta / 2
        T = D * np.sin(theta / 2)
    return A, P, T

def calc_Q(y, channel, S, n, params):
    if y <= 1e-9: return 0.0
    A, P, T = section_props(channel, y, params)
    if P < 1e-9: return 0.0
    R = A / P
    return (1 / n) * A * (R ** (2/3)) * (S ** 0.5)

def residual_normal(y, channel, S, n, Q, params):
    return calc_Q(y, channel, S, n, params) - Q

def residual_critical(y, channel, Q, params):
    if y <= 1e-9: return -(Q**2)
    A, P, T = section_props(channel, y, params)
    if T < 1e-9 or A < 1e-9: return -(Q**2)
    return (A**3 / T) - (Q**2 / 9.81)

# ─────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────
left, right = st.columns([1, 1], gap="large")
k = str(st.session_state.rc)  # key suffix — changes on reset to clear all widgets

# ══════════════════════════════════════════════
# LEFT COLUMN — INPUTS
# ══════════════════════════════════════════════
with left:
    st.subheader("⚙️ Input Parameters")

    channel = st.radio(
    "Channel shape",
    ["Rectangular", "Trapezoidal", "Triangular", "Circular"],
    horizontal=True,
    key=f"ch_{k}"
    )


    st.markdown("**Channel Geometry**")
    if channel == "Rectangular":
        b = st.number_input("Bottom width  b (m)", min_value=0.01, value=2.0, step=0.1, key=f"b_{k}")
        params = {'b': b}

    elif channel == "Trapezoidal":
        b = st.number_input("Bottom width  b (m)", min_value=0.0, value=2.0, step=0.1, key=f"b_{k}")
        z = st.number_input("Side slope  z (H : 1V)", min_value=0.0, value=1.5, step=0.1,
                            help="e.g. z=1.5 means 1.5 horizontal for every 1 vertical", key=f"z_{k}")
        params = {'b': b, 'z': z}

    elif channel == "Triangular":
        z = st.number_input("Side slope  z (H : 1V)", min_value=0.01, value=1.5, step=0.1,
                            help="e.g. z=1.5 means 1.5 horizontal for every 1 vertical", key=f"z_{k}")
        params = {'z': z}

    elif channel == "Circular":
        D = st.number_input("Pipe diameter  D (m)", min_value=0.01, value=1.0, step=0.05, key=f"D_{k}")
        params = {'D': D}

    st.markdown("**Flow Conditions**")
    S   = st.number_input("Bed slope  S (m/m)",  min_value=1e-6, value=0.001,  format="%.3f", key=f"S_{k}")
    n_v = st.number_input("Manning's Coefficient  n",         min_value=0.001, value=0.013, step=0.001, format="%.4f", key=f"n_{k}")
    Q   = st.number_input("Discharge  Q (m³/s)", min_value=0.001, value=5.0,   step=0.1,   key=f"Q_{k}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        run = st.button("▶ Calculate", use_container_width=True, type="primary")
    with c2:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.rc += 1
            st.session_state.results = None
            st.rerun()

# ══════════════════════════════════════════════
# RIGHT COLUMN — RESULTS
# ══════════════════════════════════════════════
with right:
    st.subheader("📊 Results")

    if run:
        try:
            g = 9.81
            y_max = params['D'] * 0.999 if channel == "Circular" else 500.0

            # ── Normal depth ──────────────────────────
            y_n = brentq(residual_normal, 1e-6, y_max, args=(channel, S, n_v, Q, params))
            A_n, P_n, T_n = section_props(channel, y_n, params)
            R_n  = A_n / P_n
            V_n  = Q   / A_n
            Dh_n = A_n / T_n                           # hydraulic depth
            Fr_n = V_n / np.sqrt(g * Dh_n)

            # ── Critical depth ────────────────────────
            y_c = brentq(residual_critical, 1e-6, y_max, args=(channel, Q, params))
            A_c, P_c, T_c = section_props(channel, y_c, params)
            R_c  = A_c / P_c
            V_c  = Q   / A_c

            # ── Critical slope ────────────────────────
            S_c = (Q * n_v / (A_c * R_c ** (2/3))) ** 2

            st.session_state.results = dict(
                y_n=y_n, A_n=A_n, P_n=P_n, T_n=T_n, R_n=R_n, V_n=V_n, Fr_n=Fr_n,
                y_c=y_c, V_c=V_c, S_c=S_c
            )

        except ValueError:
            st.error("❌ No valid solution found. The flow may exceed channel capacity — check your inputs.")
            st.session_state.results = None

    # ── Display results ───────────────────────
    if st.session_state.results:
        r = st.session_state.results

        # Normal depth table
        st.markdown("#### 🔵 Normal Depth Conditions")
        st.table({
            "Parameter": [
                "Normal depth  yₙ (m)",
                "Flow area  A (m²)",
                "Wetted perimeter  P (m)",
                "Top width  T (m)",
                "Hydraulic radius  R (m)",
                "Velocity  V (m/s)",
                "Froude number  Fr"
            ],
            "Value": [
                f"{r['y_n']:.4f}",
                f"{r['A_n']:.4f}",
                f"{r['P_n']:.4f}",
                f"{r['T_n']:.4f}",
                f"{r['R_n']:.4f}",
                f"{r['V_n']:.4f}",
                f"{r['Fr_n']:.4f}"
            ]
        })

        fr = r['Fr_n']
        if fr < 0.99:
            st.info("🔵 **Subcritical flow** (Fr < 1) — mild slope")
        elif fr > 1.01:
            st.warning("🔵 **Supercritical flow** (Fr > 1) — steep slope")
        else:
            st.success("🟠 **Critical flow** (Fr ≈ 1)")

        # Critical depth table
        st.markdown("#### 🟠 Critical Depth Conditions")
        st.table({
            "Parameter": [
                "Critical depth  yc (m)",
                "Critical velocity  Vc (m/s)",
                "Critical slope  Sc (m/m)"
            ],
            "Value": [
                f"{r['y_c']:.4f}",
                f"{r['V_c']:.4f}",
                f"{r['S_c']:.6f}"
            ]
        })

        # Slope classification
        if r['y_n'] > r['y_c'] * 1.001:
            st.info("📌 yₙ > yc → **Mild slope** (M-profile)")
        elif r['y_n'] < r['y_c'] * 0.999:
            st.warning("📌 yₙ < yc → **Steep slope** (S-profile)")
        else:
            st.success("📌 yₙ ≈ yc → **Critical slope**")

    else:
        st.markdown(
            """
            <div style='padding: 2rem; border: 1px dashed #555; border-radius:8px; text-align:center; color:#888'>
            Results will appear here after calculation
            </div>
            """,
            unsafe_allow_html=True
        )