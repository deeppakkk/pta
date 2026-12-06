import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

st.set_page_config(page_title="Pressure Transient Analysis", page_icon="🛢️", layout="wide")

@st.cache_data
def make_sample():
    rng = np.random.default_rng(7)
    tp = 120.0
    dt = np.geomspace(0.03, 30.0, 79)
    horner = (tp + dt) / dt
    pws = 6102.0 - 85.0 * np.log10(horner) + rng.normal(0, 0.45, len(dt))
    return pd.DataFrame({"t (hrs)": dt, "Pwf (psia)": pws})

def excel_bytes(df):
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="PTA_Data")
    return bio.getvalue()

def read_upload(file):
    return pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)

def bourdet_derivative(t, p, window=1.0):
    """Three-point logarithmic derivative for irregularly spaced time data."""
    t = np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    x = np.log(t)
    result = np.full(len(p), np.nan)
    for i in range(1, len(p)-1):
        left, right = x[i]-x[i-1], x[i+1]-x[i]
        if left <= 0 or right <= 0 or min(left, right) < max(window, 1e-8)*0.15:
            continue
        m1 = (p[i]-p[i-1])/left
        m2 = (p[i+1]-p[i])/right
        result[i] = (m1*right + m2*left)/(left+right)
    return result

def safe_fit(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope*x + intercept
    ss_res, ss_tot = np.sum((y-pred)**2), np.sum((y-y.mean())**2)
    return slope, intercept, 1-ss_res/ss_tot if ss_tot > 0 else np.nan

st.title("Pressure transient Analysis")
with st.sidebar:
    st.number_input("Viscosity(cp)", min_value=0.001, value=0.80, step=0.05, format="%.2f", key="mu")
    st.number_input("Flow rate(stb/day)", min_value=0.01, value=500.0, step=10.0, key="q")
    st.number_input("Wellbore Radius (ft)", min_value=0.001, value=0.20, step=0.01, format="%.2f", key="rw")
    st.number_input("Initial Reservoir Pressure(psi)", min_value=0.0, value=6102.0, step=10.0, key="pi")
    st.number_input("Formation Volume Factor(bbl/stb)", min_value=0.01, value=1.13, step=0.01, key="bo")
    st.number_input("formation thickness(feet)", min_value=0.1, value=70.0, step=1.0, key="h")
    st.number_input("Porosity", min_value=0.001, max_value=0.6, value=0.10, step=0.01, key="phi")
    st.number_input("Compressibility(psi)", min_value=1e-8, value=0.0000170, step=0.000001, format="%.7f", key="ct")
    st.number_input("Production time before shut-in (hrs)", min_value=0.01, value=120.0, step=1.0, key="tp")
    st.number_input("Flowing pressure before shut-in (psia)", min_value=0.0, value=5800.0, step=10.0, key="pwf")

st.write("Choose an Excel file")
uploaded = st.file_uploader("Upload", type=["xlsx", "xls", "csv"], label_visibility="collapsed")
sample = make_sample()
use_sample = st.checkbox("Give result on sample data", value=uploaded is None)
if uploaded is not None:
    try:
        raw = read_upload(uploaded)
    except Exception as exc:
        st.error(f"Unable to read the uploaded file: {exc}")
        st.stop()
elif use_sample:
    raw = sample.copy()
else:
    st.info("Upload an Excel/CSV file or select 'Give result on sample data'.")
    st.stop()

if raw.empty or len(raw.columns) < 2:
    st.error("The selected file must contain at least two columns and one data row.")
    st.stop()

st.write("Data from the uploaded file:")
st.dataframe(raw, use_container_width=True, height=430)
cols = list(raw.columns)

def guess_col(words, fallback):
    for i, col in enumerate(cols):
        if any(w in str(col).lower() for w in words):
            return i
    return min(fallback, len(cols)-1)

c1, c2 = st.columns(2)
with c1:
    xcol = st.selectbox("Select X-axis column", cols, index=guess_col(["time", "t (", "delta"], 0))
with c2:
    ycol = st.selectbox("Select Y-axis column", cols, index=guess_col(["pressure", "pwf", "pws"], 1))
if xcol == ycol:
    st.warning("Choose different columns for time and pressure.")
    st.stop()

data = raw[[xcol, ycol]].copy()
data.columns = ["time_hr", "pressure_psi"]
data["time_hr"] = pd.to_numeric(data["time_hr"], errors="coerce")
data["pressure_psi"] = pd.to_numeric(data["pressure_psi"], errors="coerce")
data = data.replace([np.inf, -np.inf], np.nan).dropna()
data = data[data.time_hr > 0].sort_values("time_hr").drop_duplicates("time_hr").reset_index(drop=True)
if len(data) < 6:
    st.error("At least six valid observations with positive time are required.")
    st.stop()

if st.button("Generate Linear Plot"):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(data.time_hr, data.pressure_psi, "o-", ms=4)
    ax.set(xlabel="Time (hrs)", ylabel="Pressure (psia)", title="Pressure versus time")
    ax.grid(True, alpha=.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.header("Transient Flow curve at constant flow rate")
if st.button("Generate Semilog-Plot"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogx(data.time_hr, data.pressure_psi, "o-", ms=4)
    ax.set(xlabel="Time after shut-in (hrs)", ylabel="Pressure (psia)", title="Semilog pressure-buildup plot")
    ax.grid(True, which="both", alpha=.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.subheader("For selection the time period the slicer will be given below")
max_row = len(data)-1
start_row = st.slider("Select start row", 0, max_row-3, 0)
end_row = st.slider("Select end row", start_row+3, max_row, max_row)
selected = data.iloc[start_row:end_row+1].copy()

st.header("Estimation of Permeability and Skin")
st.write("Note: For estimation permeability and skin select the proper IARF region using slicer")
if st.button("Generate IARF region Plot"):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogx(data.time_hr, data.pressure_psi, "o-", color="0.45", label="All observations")
    ax.semilogx(selected.time_hr, selected.pressure_psi, "o-", label="Selected IARF interval")
    ax.set(xlabel="Time after shut-in (hrs)", ylabel="Pressure (psia)", title="Selected IARF region")
    ax.grid(True, which="both", alpha=.3)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

iarf_fit = safe_fit(np.log10(selected.time_hr), selected.pressure_psi)
if iarf_fit:
    iarf_slope, iarf_intercept, iarf_r2 = iarf_fit
    m = abs(iarf_slope)
    k_semilog = 162.6*st.session_state.q*st.session_state.mu*st.session_state.bo/(m*st.session_state.h) if m > 0 else np.nan
    p1hr = iarf_intercept
    skin_semilog = 1.151*((p1hr-st.session_state.pwf)/m - np.log10(k_semilog/(st.session_state.phi*st.session_state.mu*st.session_state.ct*st.session_state.rw**2)) + 3.23) if np.isfinite(k_semilog) and k_semilog > 0 else np.nan
    st.caption(f"Selected interval: rows {start_row}–{end_row} | slope = {iarf_slope:.3f} psi/log cycle | R² = {iarf_r2:.4f}")
    a, b, c = st.columns(3)
    a.metric("Permeability (semilog)", f"{k_semilog:.2f} mD" if np.isfinite(k_semilog) else "N/A")
    b.metric("Skin (semilog)", f"{skin_semilog:.2f}" if np.isfinite(skin_semilog) else "N/A")
    c.metric("IARF fit R²", f"{iarf_r2:.4f}" if np.isfinite(iarf_r2) else "N/A")
else:
    st.info("Select at least four usable points in the IARF interval.")

st.header("Wellbore Storage")
st.markdown("- Wellbore storage refers to the initial phase when production comes from fluid expansion in the wellbore, not the reservoir.")
st.write("Note: For estimation wellbore constant select the proper wellbore region using slicer")
w_start = st.slider("Select wellbore start row", 0, max_row-3, 0, key="w_start")
w_end = st.slider("Select wellbore end row", w_start+3, max_row, min(max_row, max(w_start+3, min(12, max_row))), key="w_end")
wdata = data.iloc[w_start:w_end+1]
if st.button("Generate WellBore Storage region Plot"):
    dp_all = np.abs(data.pressure_psi.to_numpy()-st.session_state.pwf)
    dp_w = np.abs(wdata.pressure_psi.to_numpy()-st.session_state.pwf)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.loglog(data.time_hr, np.maximum(dp_all, 1e-9), "o-", color="0.65", label="All data")
    ax.loglog(wdata.time_hr, np.maximum(dp_w, 1e-9), "o-", label="Selected wellbore region")
    ax.set(xlabel="Time after shut-in (hrs)", ylabel="|Pressure change| (psi)", title="Wellbore storage diagnostic")
    ax.grid(True, which="both", alpha=.3)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    fit_ws = safe_fit(np.log10(wdata.time_hr), np.log10(np.maximum(dp_w, 1e-9)))
    if fit_ws:
        st.metric("Early-time log-log slope (diagnostic)", f"{fit_ws[0]:.3f}")
        st.caption("A slope near +1 on a pressure-change versus time log-log plot is commonly consistent with wellbore-storage-dominated behavior; confirm using the derivative response.")

st.header("Pressure derivative Plot")
a1, a2 = st.columns(2)
with a1:
    aval = st.number_input("Enter the value of a:", value=135.00, step=1.0, format="%.2f")
with a2:
    bval = st.number_input("Enter the value of b:", value=0.00, step=0.1, format="%.2f")
if st.button("Generate Derivative Log-Plot"):
    dp = data.pressure_psi.to_numpy()-st.session_state.pwf
    deriv = bourdet_derivative(data.time_hr.to_numpy(), dp)
    positive = (dp > 0) & np.isfinite(dp)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.loglog(data.time_hr[positive], dp[positive], "o-", ms=3, label="Pressure change, Δp")
    dpos = np.isfinite(deriv) & (deriv > 0)
    if dpos.any():
        ax.loglog(data.time_hr[dpos], deriv[dpos], "s-", ms=3, label="Bourdet pressure derivative")
    if np.isfinite(aval) and np.isfinite(bval) and aval > 0:
        xx = np.geomspace(data.time_hr.min(), data.time_hr.max(), 100)
        ax.loglog(xx, aval*xx**bval, "--", label=f"Reference: a·tᵇ (a={aval:g}, b={bval:g})")
    ax.set(xlabel="Time after shut-in (hrs)", ylabel="Pressure / derivative (psi)", title="Log-log pressure and derivative plot")
    ax.grid(True, which="both", alpha=.3)
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("The a and b inputs define an optional reference power-law curve a·tᵇ; they do not alter measured pressure or derivative data.")

if st.button("Estimation of K and S using derivative method"):
    dp = data.pressure_psi.to_numpy()-st.session_state.pwf
    deriv = bourdet_derivative(data.time_hr.to_numpy(), dp)
    mask = (data.index >= start_row) & (data.index <= end_row) & np.isfinite(deriv) & (deriv > 0)
    plateau = float(np.nanmedian(deriv[mask])) if np.any(mask) else np.nan
    k_deriv = 70.6*st.session_state.q*st.session_state.bo*st.session_state.mu/(plateau*st.session_state.h) if np.isfinite(plateau) and plateau > 0 else np.nan
    skin_deriv = 1.151*((p1hr-st.session_state.pwf)/m - np.log10(k_deriv/(st.session_state.phi*st.session_state.mu*st.session_state.ct*st.session_state.rw**2)) + 3.23) if iarf_fit and np.isfinite(k_deriv) and k_deriv > 0 and m > 0 else np.nan
    d1, d2, d3 = st.columns(3)
    d1.metric("Derivative plateau", f"{plateau:.3f} psi" if np.isfinite(plateau) else "N/A")
    d2.metric("Permeability (derivative)", f"{k_deriv:.2f} mD" if np.isfinite(k_deriv) else "N/A")
    d3.metric("Skin (derivative-assisted)", f"{skin_deriv:.2f}" if np.isfinite(skin_deriv) else "N/A")
    st.caption("K uses k = 70.6 q Bo μ /(h·derivative), for derivative d(Δp)/dln(t). Skin is approximate and uses the selected semilog interval. Verify units, pressure datum and radial-flow plateau before interpretation.")

st.header("Some sample dataset")
st.download_button("Download Sample Excel file", excel_bytes(sample), "sample_pta_data.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with st.expander("Engineering assumptions and limitations"):
    st.markdown("""
    - Assumes a single-rate oil pressure-buildup test with constant pre-shut-in rate.
    - Time is elapsed shut-in time in hours; pressure is psia; rate is STB/day; viscosity is cP; Bo is rb/STB; thickness and wellbore radius are ft.
    - The selected IARF interval must represent infinite-acting radial flow. The app does not automatically identify flow regimes.
    - The derivative is a three-point logarithmic derivative for irregularly spaced data; noisy data can still require smoothing.
    - Permeability and skin estimates are screening estimates. Verify pressure datum, units, test conditions, flow regime and equations against a trusted well-test reference before field use.
    - The a and b inputs draw a reference power-law curve and are not empirical correction factors.
    """)
