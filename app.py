import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

st.set_page_config(page_title="Pressure Transient Analysis", page_icon="🛢️", layout="wide")

st.title("Pressure Transient Analysis Workbench")
st.caption("Pressure-buildup interpretation • Horner analysis • Log-log pressure derivative")

st.warning(
    "Engineering-use note: This is an educational screening tool. Results depend on the validity of "
    "the input data, unit consistency, test assumptions and selection of the radial-flow interval. "
    "Verify interpretations independently before using them for field decisions."
)

@st.cache_data
def make_sample():
    # Synthetic buildup dataset with a broadly linear Horner response plus small deterministic noise.
    rng = np.random.default_rng(7)
    tp = 120.0  # hours
    dt = np.geomspace(0.03, 30.0, 65)
    H = (tp + dt) / dt
    p0 = 6100.0
    m = 85.0
    # Pressure buildup trend: pws = intercept - m*log10(H); values rise as H falls.
    pws = p0 - m * np.log10(H) + rng.normal(0, 1.2, len(dt))
    return pd.DataFrame({"shut_in_time_hr": dt, "pressure_psi": pws})

def to_excel_bytes(df):
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="BuildupData")
    bio.seek(0)
    return bio.getvalue()

def bourdet_derivative(t, y):
    """Simple centered derivative dy/dln(t), using adjacent points in log-time."""
    x = np.log(t)
    d = np.full_like(y, np.nan, dtype=float)
    for i in range(1, len(y)-1):
        if x[i+1] > x[i-1]:
            d[i] = (y[i+1] - y[i-1]) / (x[i+1] - x[i-1])
    return d

with st.sidebar:
    st.header("Reservoir & fluid inputs")
    q = st.number_input("Oil rate before shut-in, q (STB/day)", min_value=0.01, value=500.0, step=10.0)
    mu = st.number_input("Oil viscosity, μ (cP)", min_value=0.001, value=0.80, step=0.05, format="%.3f")
    Bo = st.number_input("Formation volume factor, Bo (rb/STB)", min_value=0.01, value=1.13, step=0.01)
    h = st.number_input("Net pay thickness, h (ft)", min_value=0.1, value=70.0, step=1.0)
    phi = st.number_input("Porosity, φ (fraction)", min_value=0.001, max_value=0.6, value=0.10, step=0.01)
    ct = st.number_input("Total compressibility, ct (1/psi)", min_value=1e-8, value=1.70e-5, step=1e-6, format="%.2e")
    rw = st.number_input("Wellbore radius, rw (ft)", min_value=0.01, value=0.20, step=0.01)
    tp = st.number_input("Production time before shut-in, tp (hr)", min_value=0.01, value=120.0, step=1.0)
    p_wf = st.number_input("Flowing pressure immediately before shut-in (psi)", min_value=0.0, value=5800.0, step=10.0)

st.subheader("1. Load pressure-buildup data")
st.write("Upload an Excel or CSV file containing shut-in time and pressure. Required fields: time after shut-in (hours) and shut-in pressure (psi).")

sample = make_sample()
c1, c2 = st.columns([2, 1])
with c1:
    uploaded = st.file_uploader("Upload test data", type=["xlsx", "xls", "csv"])
with c2:
    st.download_button("Download sample CSV", sample.to_csv(index=False).encode("utf-8"), "sample_pta_buildup.csv", "text/csv")
    st.download_button("Download sample Excel", to_excel_bytes(sample), "sample_pta_buildup.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

if uploaded is not None:
    try:
        if uploaded.name.lower().endswith(".csv"):
            raw = pd.read_csv(uploaded)
        else:
            raw = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Could not read the uploaded file: {e}")
        st.stop()
else:
    use_sample = st.checkbox("Use synthetic sample data", value=True)
    raw = sample.copy() if use_sample else pd.DataFrame()

if raw.empty:
    st.info("Upload a dataset or select the synthetic sample data to continue.")
    st.stop()

st.write("Preview")
st.dataframe(raw.head(10), use_container_width=True)

cols = list(raw.columns)
default_t = next((i for i, c in enumerate(cols) if str(c).lower() in ["shut_in_time_hr", "time_hr", "time", "delta_t_hr", "dt_hr"]), 0)
default_p = next((i for i, c in enumerate(cols) if "pressure" in str(c).lower() or str(c).lower() in ["pws", "pressure_psi"]), min(1, len(cols)-1))
m1, m2 = st.columns(2)
with m1:
    time_col = st.selectbox("Shut-in time column (hours)", cols, index=default_t)
with m2:
    pressure_col = st.selectbox("Shut-in pressure column (psi)", cols, index=default_p)

data = raw[[time_col, pressure_col]].copy()
data.columns = ["dt_hr", "pws_psi"]
data["dt_hr"] = pd.to_numeric(data["dt_hr"], errors="coerce")
data["pws_psi"] = pd.to_numeric(data["pws_psi"], errors="coerce")
data = data.dropna().query("dt_hr > 0").sort_values("dt_hr").drop_duplicates("dt_hr").reset_index(drop=True)

if len(data) < 6:
    st.error("At least six valid, positive-time pressure observations are required.")
    st.stop()

st.success(f"Loaded {len(data)} valid observations.")

st.subheader("2. Horner buildup analysis")
data["horner_ratio"] = (tp + data["dt_hr"]) / data["dt_hr"]
data["log_horner"] = np.log10(data["horner_ratio"])

st.markdown("Select the interval that appears linear on the Horner plot. Avoid early-time wellbore-storage data and late-time boundary effects.")
lo, hi = st.columns(2)
with lo:
    fit_start = st.number_input("Fit start row (1-based)", min_value=1, max_value=len(data)-3, value=2, step=1)
with hi:
    fit_end = st.number_input("Fit end row (1-based)", min_value=4, max_value=len(data), value=len(data)-2, step=1)

start_idx = int(fit_start)-1
end_idx = int(fit_end)
if end_idx - start_idx < 3:
    st.error("Select at least four points for the regression interval.")
    st.stop()

fit = data.iloc[start_idx:end_idx]
slope, intercept = np.polyfit(fit["log_horner"], fit["pws_psi"], 1)
pred = slope * fit["log_horner"] + intercept
ss_res = float(np.sum((fit["pws_psi"] - pred)**2))
ss_tot = float(np.sum((fit["pws_psi"] - fit["pws_psi"].mean())**2))
r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan
m_abs = abs(float(slope))

# Field-unit oil permeability equation; slope is psi per log10 cycle.
k_md = 162.6 * q * mu * Bo / (m_abs * h) if m_abs > 0 else np.nan

# One-hour pressure from fitted Horner line; H at dt=1 hour.
p_1hr = slope * np.log10((tp + 1.0)/1.0) + intercept
# Standard semilog buildup skin estimate (field units), using p1hr and pre-shut-in flowing pressure.
skin = 1.151 * (((p_1hr - p_wf)/m_abs) - np.log10(k_md/(phi*mu*ct*rw**2)) + 3.23) if m_abs > 0 and k_md > 0 else np.nan

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(data["log_horner"], data["pws_psi"], label="Measured data", s=28)
xline = np.linspace(data["log_horner"].min(), data["log_horner"].max(), 200)
ax.plot(xline, slope*xline + intercept, label="Selected-interval regression", linewidth=2)
ax.axvspan(fit["log_horner"].min(), fit["log_horner"].max(), alpha=0.12, label="Regression interval")
ax.set_xlabel("log10(Horner ratio)")
ax.set_ylabel("Shut-in pressure (psi)")
ax.set_title("Horner plot")
ax.grid(True, alpha=0.3)
ax.legend()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

r1, r2c, r3, r4 = st.columns(4)
r1.metric("Semilog slope |m|", f"{m_abs:,.2f} psi/cycle")
r2c.metric("Permeability estimate", f"{k_md:,.2f} mD" if np.isfinite(k_md) else "N/A")
r3.metric("Skin estimate", f"{skin:,.2f}" if np.isfinite(skin) else "N/A")
r4.metric("Fit R²", f"{r2:.4f}" if np.isfinite(r2) else "N/A")

st.caption(
    "Permeability uses the conventional field-unit oil buildup relation k = 162.6 q μ Bo / (m h). "
    "Skin uses the semilog Horner approximation and is sensitive to the selected straight-line interval, "
    "pressure datum, flowing pressure and assumptions."
)

with st.expander("Show regression and calculated values"):
    st.write({
        "Regression slope (psi per log10 cycle)": float(slope),
        "Regression intercept (psi)": float(intercept),
        "R-squared": float(r2),
        "Estimated p at 1 hour shut-in (psi)": float(p_1hr),
        "Estimated permeability (mD)": float(k_md),
        "Estimated skin": float(skin)
    })

st.subheader("3. Log-log pressure change and derivative")
st.write(
    "For buildup data, this screening plot uses pressure change Δp = pws − pwf and a centered "
    "finite-difference derivative d(Δp)/dln(Δt). It is a simple derivative estimate, not a full "
    "Bourdet derivative implementation."
)
dp = data["pws_psi"].to_numpy() - p_wf
deriv = bourdet_derivative(data["dt_hr"].to_numpy(), dp)
valid = (data["dt_hr"].to_numpy() > 0) & (dp > 0)
fig2, ax2 = plt.subplots(figsize=(9, 5))
ax2.loglog(data.loc[valid, "dt_hr"], dp[valid], "o-", label="Δp = pws − pwf")
dvalid = valid & np.isfinite(deriv) & (deriv > 0)
if np.any(dvalid):
    ax2.loglog(data.loc[dvalid, "dt_hr"], deriv[dvalid], "s-", label="d(Δp)/dln(Δt)")
ax2.set_xlabel("Shut-in time, Δt (hr)")
ax2.set_ylabel("Pressure change / derivative (psi)")
ax2.set_title("Log-log pressure-change and derivative diagnostic")
ax2.grid(True, which="both", alpha=0.3)
ax2.legend()
st.pyplot(fig2, use_container_width=True)
plt.close(fig2)

st.info(
    "Interpretation guide (not automatic classification): an early unit-slope trend can indicate wellbore storage; "
    "a stable derivative plateau can indicate infinite-acting radial flow; late-time derivative changes may indicate "
    "boundary effects or other heterogeneity. Confirm with test context and appropriate diagnostic methods."
)

st.subheader("4. Export interpreted dataset")
out = data.copy()
out["pressure_change_psi"] = dp
out["loglog_derivative_psi"] = deriv
out["horner_fit_psi"] = slope*out["log_horner"] + intercept
st.download_button("Download interpreted results (CSV)", out.to_csv(index=False).encode("utf-8"),
                   "pta_interpreted_results.csv", "text/csv")
st.download_button("Download interpreted results (Excel)", to_excel_bytes(out),
                   "pta_interpreted_results.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with st.expander("Assumptions and limitations"):
    st.markdown("""
    - Designed for a single-rate oil pressure-buildup test with constant pre-shut-in rate.
    - Uses field units: q in STB/day, μ in cP, Bo in rb/STB, h and rw in ft, pressure in psi, time in hours.
    - The conventional semilog permeability relation assumes an appropriate radial-flow straight-line interval.
    - The skin estimate is approximate and requires consistent pressure datum and a representative flowing pressure immediately before shut-in.
    - The derivative shown is a centered finite-difference estimate; noisy or irregularly spaced data may require smoothing and a proper Bourdet derivative.
    - Multiphase flow, variable rates, changing well conditions, phase behavior, non-Darcy flow, partial penetration and complex boundaries are not fully modelled.
    - The app does not independently validate data quality or guarantee unique flow-regime identification.
    """)
