# Pressure Transient Analysis Workbench

## Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/
2. Sign in with GitHub and select the `deeppakkk/pta` repository.
3. Choose branch `main` and main file path `app.py`.
4. Click **Deploy**.

## Run locally
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Input format
Upload CSV or Excel with:
- `shut_in_time_hr`: elapsed time after shut-in, in hours; positive values.
- `pressure_psi`: measured shut-in pressure, in psi.

You can also choose the synthetic sample dataset in the app.

## What it does
- Horner ratio and Horner plot.
- User-selected straight-line regression interval.
- Semilog slope, R-squared, permeability estimate and approximate skin estimate.
- Log-log pressure-change and centered finite-difference derivative diagnostic.
- CSV/Excel export of interpreted data.

## Important
This is an educational screening application, not a validated commercial PTA package. The derivative is a simple centered finite-difference estimate, not a full Bourdet derivative. Validate equations, assumptions, units, regression interval and results against course references or established PTA software before presenting engineering conclusions.
