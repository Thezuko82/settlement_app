
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from io import BytesIO
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import LineChart, Reference
from openpyxl.utils.dataframe import dataframe_to_rows

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TLM Settlement Analysis",
    page_icon="🏗️",
    layout="wide"
)

st.title("Three-Layer Landfill Model (TLM)")
st.subheader("Time-Dependent Settlement Analysis and Experimental Validation")

st.markdown("""
This application estimates settlement in a three-layer landfill system
and compares numerical predictions with experimental measurements.
""")

# ============================================================
# MODEL FUNCTIONS
# ============================================================

def terzaghi_average_degree_of_consolidation(Cv, time_seconds, Hdr):
    """
    Average degree of consolidation using the 1-D Terzaghi
    solution for a uniform initial excess pore-pressure distribution.

    Hdr = maximum drainage path in metres.
    """

    if Cv <= 0 or Hdr <= 0:
        return np.zeros_like(time_seconds)

    Tv = Cv * time_seconds / (Hdr ** 2)

    U = np.zeros_like(Tv, dtype=float)

    for m in range(50):
        n = 2 * m + 1
        U += (
            8 / (np.pi ** 2)
            * (1 / n ** 2)
            * np.exp(-(n ** 2) * (np.pi ** 2) * Tv / 4)
        )

    U = 1 - U

    return np.clip(U, 0, 1)


def calculate_settlement(
    time_hours,
    H,
    Cc,
    e0,
    sigma0,
    q,
    Cv,
    Hdr,
    immediate_fraction,
    use_secondary,
    C_alpha,
    eop,
    t_ref_hours,
    use_biological,
    bio_strain,
    bio_rate
):
    """
    Settlement model:
      1. Immediate settlement
      2. Primary consolidation settlement
      3. Secondary compression
      4. Biological settlement

    All settlement outputs are in metres.
    """

    time_hours = np.asarray(time_hours, dtype=float)
    time_seconds = time_hours * 3600

    if sigma0 <= 0:
        raise ValueError("Initial effective stress must be positive.")

    if e0 <= -1:
        raise ValueError("Initial void ratio must be greater than -1.")

    if Cc < 0 or H < 0 or Cv < 0:
        raise ValueError("Thickness, Cc and Cv cannot be negative.")

    # Cc-based ultimate mechanical compression
    S_mechanical = (
        H * Cc / (1 + e0)
        * np.log10((sigma0 + q) / sigma0)
    )

    # Partition mechanical compression into immediate and primary
    S_immediate = immediate_fraction * S_mechanical

    U = terzaghi_average_degree_of_consolidation(
        Cv, time_seconds, Hdr
    )

    S_primary = (
        (1 - immediate_fraction)
        * S_mechanical
        * U
    )

    # Secondary compression
    S_secondary = np.zeros_like(time_hours)

    if use_secondary and C_alpha > 0:
        if eop <= -1:
            raise ValueError("End-of-primary void ratio must be greater than -1.")

        t_safe = np.maximum(time_hours, t_ref_hours)

        active = time_hours > t_ref_hours

        S_secondary[active] = (
            H * C_alpha / (1 + eop)
            * np.log10(t_safe[active] / t_ref_hours)
        )

    # Biological settlement: first-order asymptotic model
    S_biological = np.zeros_like(time_hours)

    if use_biological:
        time_days = time_hours / 24

        S_biological = (
            H * bio_strain
            * (1 - np.exp(-bio_rate * time_days))
        )

    S_total = (
        S_immediate
        + S_primary
        + S_secondary
        + S_biological
    )

    return {
        "Immediate_m": np.full_like(time_hours, S_immediate),
        "Primary_m": S_primary,
        "Secondary_m": S_secondary,
        "Biological_m": S_biological,
        "Total_m": S_total,
        "Degree_of_Consolidation": U
    }


def calculate_metrics(actual, predicted):
    """Calculate statistical performance indicators."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    residual = predicted - actual

    mae = np.mean(np.abs(residual))
    rmse = np.sqrt(np.mean(residual ** 2))
    bias = np.mean(residual)

    ss_res = np.sum(residual ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    r2 = (
        1 - ss_res / ss_tot
        if ss_tot > 0 else np.nan
    )

    nonzero = np.abs(actual) > 1e-10

    mape = (
        np.mean(
            np.abs(residual[nonzero] / actual[nonzero])
        ) * 100
        if np.any(nonzero) else np.nan
    )

    return {
        "MAE (mm)": mae,
        "RMSE (mm)": rmse,
        "R2": r2,
        "MAPE (%)": mape,
        "Bias (mm)": bias
    }


def get_layer_label(value):
    if pd.isna(value) or str(value).strip() == "":
        return "Total"

    value = str(value).strip().upper()

    aliases = {
        "LAYER 1": "L1",
        "LAYER 2": "L2",
        "LAYER 3": "L3",
        "TOTAL SETTLEMENT": "Total"
    }

    return aliases.get(value, value)


# ============================================================
# SIDEBAR: GEOMETRY
# ============================================================

st.sidebar.header("1. Column Geometry")

diameter = st.sidebar.number_input(
    "Column internal diameter (m)",
    min_value=0.01,
    value=0.30,
    step=0.01
)

total_height = st.sidebar.number_input(
    "Total column height (m)",
    min_value=0.10,
    value=1.00,
    step=0.05
)

radius = diameter / 2
area = np.pi * radius ** 2

st.sidebar.caption(f"Column cross-sectional area: {area:.5f} m²")

st.sidebar.markdown("---")
st.sidebar.subheader("Waste Layer Thicknesses")

waste_thickness = []

for i in range(3):
    value = st.sidebar.number_input(
        f"Waste layer {i+1} thickness (m)",
        min_value=0.01,
        value=0.2833,
        step=0.01,
        key=f"waste_{i}"
    )
    waste_thickness.append(value)

st.sidebar.subheader("Gravel Drainage Layers")

gravel_thickness = []

for i in range(3):
    value = st.sidebar.number_input(
        f"Gravel layer {i+1} thickness (m)",
        min_value=0.0,
        value=0.05,
        step=0.01,
        key=f"gravel_{i}"
    )
    gravel_thickness.append(value)

waste_total = sum(waste_thickness)
gravel_total = sum(gravel_thickness)

st.sidebar.markdown("---")

# ============================================================
# SIDEBAR: DRAINAGE PIPE
# ============================================================

st.sidebar.header("2. Leachate Collection Pipe")

pipe_diameter = st.sidebar.number_input(
    "Pipe internal diameter (m)",
    min_value=0.001,
    value=0.02,
    step=0.001
)

number_of_pipes = st.sidebar.number_input(
    "Number of collection pipes",
    min_value=1,
    value=3,
    step=1
)

pipe_length = st.sidebar.number_input(
    "Pipe length (m)",
    min_value=0.01,
    value=0.25,
    step=0.01
)

perforation_diameter = st.sidebar.number_input(
    "Perforation diameter (mm)",
    min_value=0.1,
    value=5.0,
    step=0.5
)

number_of_holes = st.sidebar.number_input(
    "Number of perforations per pipe",
    min_value=0,
    value=10,
    step=1
)

pipe_area = (
    np.pi * pipe_diameter ** 2 / 4
)

total_pipe_area = pipe_area * number_of_pipes

perforation_area = (
    number_of_holes
    * number_of_pipes
    * np.pi
    * (perforation_diameter / 1000) ** 2 / 4
)

# ============================================================
# SIDEBAR: HYDRAULIC PARAMETERS
# ============================================================

st.sidebar.header("3. Hydraulic Parameters")

Kr = st.sidebar.number_input(
    "Radial hydraulic conductivity Kr (m/s)",
    min_value=0.0,
    value=0.0028,
    format="%.6f"
)

Kz = st.sidebar.number_input(
    "Vertical hydraulic conductivity Kz (m/s)",
    min_value=0.0,
    value=0.0032,
    format="%.6f"
)

porosity = st.sidebar.number_input(
    "Effective porosity",
    min_value=0.01,
    max_value=1.0,
    value=0.45,
    step=0.01
)

leachate_volume = st.sidebar.number_input(
    "Initial leachate volume (litres)",
    min_value=0.0,
    value=1.0,
    step=0.5
)

st.sidebar.caption(
    "Hydraulic conductivity, pipe dimensions and porosity are "
    "recorded as hydraulic inputs. They are not directly coupled "
    "to the present settlement calculation."
)

# ============================================================
# SIDEBAR: LOAD PARAMETERS
# ============================================================

st.sidebar.header("4. Surcharge Loading")

gravity = 9.81

load_cases = [0.5, 1.0, 1.5]

custom_load = st.sidebar.number_input(
    "Additional custom surcharge mass (kg)",
    min_value=0.0,
    value=0.0,
    step=0.5
)

plate_diameter = st.sidebar.number_input(
    "Load plate diameter (m)",
    min_value=0.01,
    value=diameter,
    step=0.01
)

plate_area = np.pi * (plate_diameter / 2) ** 2

if plate_area <= 0:
    st.error("Load plate area must be positive.")
    st.stop()

all_loads = load_cases.copy()

if custom_load > 0:
    all_loads.append(custom_load)

# ============================================================
# SIDEBAR: TIME PARAMETERS
# ============================================================

st.sidebar.header("5. Time Parameters")

analysis_years = st.sidebar.number_input(
    "Analysis duration (years)",
    min_value=0.01,
    value=10.0,
    step=0.5
)

number_of_points = st.sidebar.slider(
    "Number of time steps",
    min_value=100,
    max_value=2000,
    value=500,
    step=100
)

time_end_hours = analysis_years * 365.25 * 24

# ============================================================
# SIDEBAR: MATERIAL PARAMETERS
# ============================================================

st.sidebar.header("6. Material Properties")

st.sidebar.caption(
    "Replace these illustrative defaults with laboratory-derived "
    "properties before interpreting the predictions."
)

layer_parameters = []

for i in range(3):

    with st.sidebar.expander(f"Layer {i+1} properties", expanded=(i == 0)):

        Cc = st.number_input(
            f"L{i+1}: Compression index Cc",
            min_value=0.0,
            value=0.20,
            step=0.01,
            key=f"Cc_{i}"
        )

        e0 = st.number_input(
            f"L{i+1}: Initial void ratio e0",
            min_value=0.0,
            value=1.0,
            step=0.05,
            key=f"e0_{i}"
        )

        sigma0 = st.number_input(
            f"L{i+1}: Initial effective stress (kPa)",
            min_value=0.01,
            value=[5.0, 8.0, 11.0][i],
            step=0.5,
            key=f"sigma0_{i}"
        )

        Cv = st.number_input(
            f"L{i+1}: Coefficient of consolidation Cv (m²/s)",
            min_value=0.0,
            value=1e-7,
            format="%.2e",
            key=f"Cv_{i}"
        )

        Hdr = st.number_input(
            f"L{i+1}: Drainage path (m)",
            min_value=0.001,
            value=0.14165,
            step=0.005,
            key=f"Hdr_{i}"
        )

        immediate_fraction = st.slider(
            f"L{i+1}: Immediate fraction",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.05,
            key=f"immediate_{i}"
        )

        use_secondary = st.checkbox(
            f"L{i+1}: Include secondary compression",
            value=True,
            key=f"secondary_{i}"
        )

        C_alpha = st.number_input(
            f"L{i+1}: Secondary compression index Cα",
            min_value=0.0,
            value=0.01,
            step=0.001,
            key=f"Calpha_{i}"
        )

        eop = st.number_input(
            f"L{i+1}: Void ratio at end of primary eop",
            min_value=0.0,
            value=0.80,
            step=0.05,
            key=f"eop_{i}"
        )

        t_ref = st.number_input(
            f"L{i+1}: Secondary reference time (hours)",
            min_value=0.01,
            value=100.0,
            step=10.0,
            key=f"tref_{i}"
        )

        use_biological = st.checkbox(
            f"L{i+1}: Include biological settlement",
            value=False,
            key=f"bio_{i}"
        )

        bio_strain = st.number_input(
            f"L{i+1}: Ultimate biological strain",
            min_value=0.0,
            value=0.05,
            step=0.01,
            key=f"strain_{i}"
        )

        bio_rate = st.number_input(
            f"L{i+1}: Biological rate constant (1/day)",
            min_value=0.0,
            value=0.05,
            step=0.01,
            key=f"rate_{i}"
        )

    layer_parameters.append({
        "H": waste_thickness[i],
        "Cc": Cc,
        "e0": e0,
        "sigma0": sigma0,
        "Cv": Cv,
        "Hdr": Hdr,
        "immediate_fraction": immediate_fraction,
        "use_secondary": use_secondary,
        "C_alpha": C_alpha,
        "eop": eop,
        "t_ref": t_ref,
        "use_biological": use_biological,
        "bio_strain": bio_strain,
        "bio_rate": bio_rate
    })

# ============================================================
# GEOMETRY CHECKS
# ============================================================

st.header("A. Geometry and Model Checks")

geometry_data = pd.DataFrame({
    "Parameter": [
        "Column diameter",
        "Column total height",
        "Waste layer total thickness",
        "Gravel layer total thickness",
        "Waste volume",
        "Gravel volume",
        "Total pipe cross-sectional area",
        "Total perforation area"
    ],
    "Value": [
        diameter,
        total_height,
        waste_total,
        gravel_total,
        area * waste_total,
        area * gravel_total,
        total_pipe_area,
        perforation_area
    ],
    "Unit": [
        "m", "m", "m", "m", "m³", "m³", "m²", "m²"
    ]
})

st.dataframe(geometry_data, use_container_width=True)

if waste_total + gravel_total > total_height + 1e-6:
    st.error(
        "The combined waste and gravel thickness exceeds the column height."
    )
    st.stop()

if abs(waste_total + gravel_total - total_height) > 0.01:
    st.warning(
        "The sum of waste and gravel thicknesses does not exactly "
        "match the column height. Check the geometry."
    )

# ============================================================
# SETTLEMENT MODEL
# ============================================================

st.header("B. Numerical Settlement Analysis")

time_hours = np.linspace(
    0,
    time_end_hours,
    number_of_points
)

model_results = {}
time_series_frames = []

for mass in all_loads:

    q = mass * gravity / plate_area / 1000  # kPa

    layer_results = []

    for i, p in enumerate(layer_parameters):

        result = calculate_settlement(
            time_hours=time_hours,
            H=p["H"],
            Cc=p["Cc"],
            e0=p["e0"],
            sigma0=p["sigma0"],
            q=q,
            Cv=p["Cv"],
            Hdr=p["Hdr"],
            immediate_fraction=p["immediate_fraction"],
            use_secondary=p["use_secondary"],
            C_alpha=p["C_alpha"],
            eop=p["eop"],
            t_ref_hours=p["t_ref"],
            use_biological=p["use_biological"],
            bio_strain=p["bio_strain"],
            bio_rate=p["bio_rate"]
        )

        layer_results.append(result)

    total_settlement = sum(
        layer["Total_m"] for layer in layer_results
    )

    model_results[mass] = {
        "layers": layer_results,
        "total_m": total_settlement,
        "q_kPa": q
    }

    frame = pd.DataFrame({
        "Time_hours": time_hours,
        "Time_days": time_hours / 24,
        "Time_years": time_hours / (24 * 365.25),
        "Load_kg": mass,
        "Surcharge_kPa": q,
        "Layer_1_mm": layer_results[0]["Total_m"] * 1000,
        "Layer_2_mm": layer_results[1]["Total_m"] * 1000,
        "Layer_3_mm": layer_results[2]["Total_m"] * 1000,
        "Total_Settlement_mm": total_settlement * 1000,
        "Degree_of_Consolidation_L1":
            layer_results[0]["Degree_of_Consolidation"],
        "Degree_of_Consolidation_L2":
            layer_results[1]["Degree_of_Consolidation"],
        "Degree_of_Consolidation_L3":
            layer_results[2]["Degree_of_Consolidation"]
    })

    time_series_frames.append(frame)

time_series_df = pd.concat(
    time_series_frames,
    ignore_index=True
)

# ============================================================
# SETTLEMENT SUMMARY
# ============================================================

summary_rows = []

for mass in all_loads:

    result = model_results[mass]

    summary_rows.append({
        "Load (kg)": mass,
        "Surcharge pressure (kPa)": result["q_kPa"],
        "Final settlement (mm)": result["total_m"][-1] * 1000,
        "Layer 1 settlement (mm)":
            result["layers"][0]["Total_m"][-1] * 1000,
        "Layer 2 settlement (mm)":
            result["layers"][1]["Total_m"][-1] * 1000,
        "Layer 3 settlement (mm)":
            result["layers"][2]["Total_m"][-1] * 1000
    })

summary_df = pd.DataFrame(summary_rows)

st.subheader("Settlement Summary")
st.dataframe(summary_df, use_container_width=True)

# ============================================================
# SETTLEMENT GRAPHS
# ============================================================

st.subheader("1. Total Settlement vs Time")

fig_total = go.Figure()

for mass in all_loads:

    result = model_results[mass]

    fig_total.add_trace(
        go.Scatter(
            x=time_hours / 24,
            y=result["total_m"] * 1000,
            mode="lines",
            name=f"{mass} kg"
        )
    )

fig_total.update_layout(
    xaxis_title="Time (days)",
    yaxis_title="Total settlement (mm)",
    hovermode="x unified",
    template="plotly_white"
)

st.plotly_chart(fig_total, use_container_width=True)

st.subheader("2. Layer-Wise Settlement")

selected_load = st.selectbox(
    "Select surcharge case",
    all_loads,
    format_func=lambda x: f"{x} kg"
)

selected_result = model_results[selected_load]

fig_layer = go.Figure()

for i in range(3):

    fig_layer.add_trace(
        go.Scatter(
            x=time_hours / 24,
            y=selected_result["layers"][i]["Total_m"] * 1000,
            mode="lines",
            name=f"Layer {i+1}"
        )
    )

fig_layer.update_layout(
    xaxis_title="Time (days)",
    yaxis_title="Settlement (mm)",
    template="plotly_white"
)

st.plotly_chart(fig_layer, use_container_width=True)

st.subheader("3. Settlement Components")

fig_components = go.Figure()

for i in range(3):

    layer = selected_result["layers"][i]

    fig_components.add_trace(
        go.Scatter(
            x=time_hours / 24,
            y=layer["Immediate_m"] * 1000,
            mode="lines",
            name=f"L{i+1} Immediate"
        )
    )

    fig_components.add_trace(
        go.Scatter(
            x=time_hours / 24,
            y=layer["Primary_m"] * 1000,
            mode="lines",
            name=f"L{i+1} Primary"
        )
    )

    fig_components.add_trace(
        go.Scatter(
            x=time_hours / 24,
            y=layer["Secondary_m"] * 1000,
            mode="lines",
            name=f"L{i+1} Secondary"
        )
    )

    fig_components.add_trace(
        go.Scatter(
            x=time_hours / 24,
            y=layer["Biological_m"] * 1000,
            mode="lines",
            name=f"L{i+1} Biological"
        )
    )

fig_components.update_layout(
    xaxis_title="Time (days)",
    yaxis_title="Settlement component (mm)",
    template="plotly_white"
)

st.plotly_chart(fig_components, use_container_width=True)

# ============================================================
# EXPERIMENTAL DATA INPUT
# ============================================================

st.header("C. Experimental Data Input and Validation")

st.markdown("""
Upload experimental measurements in CSV or Excel format, or enter
measurements manually.

**Required columns:**

- `time_hours`
- `experimental_settlement_mm`

**Optional columns:**

- `load_kg`: surcharge mass for each observation.
- `layer`: `Total`, `L1`, `L2` or `L3`.

If `load_kg` is omitted, the selected default load case below is used.
If `layer` is omitted, the data are treated as total settlement.
""")

default_validation_load = st.selectbox(
    "Default surcharge for experimental data (kg)",
    all_loads,
    format_func=lambda x: f"{x} kg",
    key="validation_load"
)

input_method = st.radio(
    "Experimental data input method",
    ["Upload CSV/Excel", "Enter manually"],
    horizontal=True
)

experimental_df = pd.DataFrame()

if input_method == "Upload CSV/Excel":

    uploaded_file = st.file_uploader(
        "Upload experimental data",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.lower().endswith(".csv"):
                experimental_df = pd.read_csv(uploaded_file)
            else:
                experimental_df = pd.read_excel(uploaded_file)

        except Exception as e:
            st.error(f"Unable to read file: {e}")

else:

    st.info(
        "Enter your observations below. Use one row for each "
        "measurement and load case."
    )

    empty_data = pd.DataFrame({
        "time_hours": [0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
        "experimental_settlement_mm":
            [0.0, 0.15, 0.28, 0.42, 0.61, 0.72, 0.85],
        "load_kg": [default_validation_load] * 7,
        "layer": ["Total"] * 7
    })

    experimental_df = st.data_editor(
        empty_data,
        num_rows="dynamic",
        use_container_width=True,
        key="manual_experimental_data"
    )

# ============================================================
# VALIDATION CALCULATIONS
# ============================================================

validation_df = pd.DataFrame()
metrics_df = pd.DataFrame()

if not experimental_df.empty:

    experimental_df.columns = [
        str(c).strip() for c in experimental_df.columns
    ]

    # Normalise column names
    column_map = {
        c.lower().strip(): c
        for c in experimental_df.columns
    }

    if (
        "time_hours" not in column_map
        or "experimental_settlement_mm" not in column_map
    ):
        st.error(
            "The dataset must contain time_hours and "
            "experimental_settlement_mm columns."
        )

    else:

        work = pd.DataFrame()

        work["time_hours"] = pd.to_numeric(
            experimental_df[column_map["time_hours"]],
            errors="coerce"
        )

        work["experimental_settlement_mm"] = pd.to_numeric(
            experimental_df[
                column_map["experimental_settlement_mm"]
            ],
            errors="coerce"
        )

        if "load_kg" in column_map:
            work["load_kg"] = pd.to_numeric(
                experimental_df[column_map["load_kg"]],
                errors="coerce"
            )
        else:
            work["load_kg"] = default_validation_load

        if "layer" in column_map:
            work["layer"] = experimental_df[
                column_map["layer"]
            ].apply(get_layer_label)
        else:
            work["layer"] = "Total"

        work = work.dropna(
            subset=[
                "time_hours",
                "experimental_settlement_mm",
                "load_kg"
            ]
        )

        work = work[
            (work["time_hours"] >= 0)
            & (work["load_kg"] > 0)
        ].copy()

        if work.empty:
            st.warning("No valid experimental observations were found.")

        else:

            validation_rows = []

            for _, row in work.iterrows():

                mass = float(row["load_kg"])
                t = float(row["time_hours"])
                layer_label = row["layer"]

                if mass not in model_results:
                    st.warning(
                        f"Load case {mass} kg is not included in "
                        "the model. Add it as a custom load."
                    )
                    continue

                if t > time_end_hours:
                    st.warning(
                        f"An observation at {t} hours exceeds the "
                        "model analysis horizon."
                    )
                    continue

                result = model_results[mass]

                if layer_label == "Total":

                    predicted_curve = result["total_m"] * 1000

                elif layer_label in ["L1", "L2", "L3"]:

                    layer_index = int(layer_label[1]) - 1

                    predicted_curve = (
                        result["layers"][layer_index]["Total_m"]
                        * 1000
                    )

                else:
                    st.warning(
                        f"Unknown layer label '{layer_label}'. "
                        "Use Total, L1, L2 or L3."
                    )
                    continue

                predicted = np.interp(
                    t,
                    time_hours,
                    predicted_curve
                )

                actual = float(
                    row["experimental_settlement_mm"]
                )

                residual = predicted - actual

                percentage_error = (
                    abs(residual / actual) * 100
                    if abs(actual) > 1e-10 else np.nan
                )

                validation_rows.append({
                    "Time_hours": t,
                    "Load_kg": mass,
                    "Layer": layer_label,
                    "Experimental_mm": actual,
                    "Predicted_mm": predicted,
                    "Residual_mm": residual,
                    "Absolute_Error_mm": abs(residual),
                    "Percentage_Error": percentage_error
                })

            validation_df = pd.DataFrame(validation_rows)

            if not validation_df.empty:

                st.subheader("Experimental vs Predicted Data")

                st.dataframe(
                    validation_df.round(5),
                    use_container_width=True
                )

                # ------------------------------------------------
                # STATISTICAL METRICS
                # ------------------------------------------------

                metric_rows = []

                for (mass, layer), group in validation_df.groupby(
                    ["Load_kg", "Layer"]
                ):

                    metrics = calculate_metrics(
                        group["Experimental_mm"],
                        group["Predicted_mm"]
                    )

                    metric_rows.append({
                        "Load_kg": mass,
                        "Layer": layer,
                        **metrics,
                        "Number_of_Observations": len(group)
                    })

                metrics_df = pd.DataFrame(metric_rows)

                st.subheader("Statistical Validation Metrics")

                st.dataframe(
                    metrics_df.round(5),
                    use_container_width=True
                )

                # ------------------------------------------------
                # EXPERIMENTAL VS PREDICTED GRAPH
                # ------------------------------------------------

                st.subheader("1. Experimental vs Predicted Settlement")

                fig_validation = go.Figure()

                for (mass, layer), group in validation_df.groupby(
                    ["Load_kg", "Layer"]
                ):

                    group = group.sort_values("Time_hours")

                    fig_validation.add_trace(
                        go.Scatter(
                            x=group["Time_hours"],
                            y=group["Experimental_mm"],
                            mode="markers",
                            name=f"Experimental {mass} kg {layer}"
                        )
                    )

                    fig_validation.add_trace(
                        go.Scatter(
                            x=group["Time_hours"],
                            y=group["Predicted_mm"],
                            mode="lines+markers",
                            name=f"Predicted {mass} kg {layer}"
                        )
                    )

                fig_validation.update_layout(
                    xaxis_title="Time (hours)",
                    yaxis_title="Settlement (mm)",
                    template="plotly_white",
                    hovermode="x unified"
                )

                st.plotly_chart(
                    fig_validation,
                    use_container_width=True
                )

                # ------------------------------------------------
                # PARITY PLOT
                # ------------------------------------------------

                st.subheader("2. Parity Plot")

                fig_parity = go.Figure()

                for (mass, layer), group in validation_df.groupby(
                    ["Load_kg", "Layer"]
                ):

                    fig_parity.add_trace(
                        go.Scatter(
                            x=group["Experimental_mm"],
                            y=group["Predicted_mm"],
                            mode="markers",
                            name=f"{mass} kg {layer}"
                        )
                    )

                minimum = min(
                    validation_df["Experimental_mm"].min(),
                    validation_df["Predicted_mm"].min()
                )

                maximum = max(
                    validation_df["Experimental_mm"].max(),
                    validation_df["Predicted_mm"].max()
                )

                fig_parity.add_trace(
                    go.Scatter(
                        x=[minimum, maximum],
                        y=[minimum, maximum],
                        mode="lines",
                        name="Perfect agreement (1:1)"
                    )
                )

                fig_parity.update_layout(
                    xaxis_title="Experimental settlement (mm)",
                    yaxis_title="Predicted settlement (mm)",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig_parity,
                    use_container_width=True
                )

                # ------------------------------------------------
                # RESIDUAL PLOT
                # ------------------------------------------------

                st.subheader("3. Residual Plot")

                fig_residual = go.Figure()

                for (mass, layer), group in validation_df.groupby(
                    ["Load_kg", "Layer"]
                ):

                    fig_residual.add_trace(
                        go.Scatter(
                            x=group["Time_hours"],
                            y=group["Residual_mm"],
                            mode="markers+lines",
                            name=f"{mass} kg {layer}"
                        )
                    )

                fig_residual.add_hline(y=0)

                fig_residual.update_layout(
                    xaxis_title="Time (hours)",
                    yaxis_title="Residual (mm)",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig_residual,
                    use_container_width=True
                )

                # ------------------------------------------------
                # PERCENTAGE ERROR GRAPH
                # ------------------------------------------------

                st.subheader("4. Percentage Error")

                fig_error = go.Figure()

                for (mass, layer), group in validation_df.groupby(
                    ["Load_kg", "Layer"]
                ):

                    fig_error.add_trace(
                        go.Scatter(
                            x=group["Time_hours"],
                            y=group["Percentage_Error"],
                            mode="markers+lines",
                            name=f"{mass} kg {layer}"
                        )
                    )

                fig_error.update_layout(
                    xaxis_title="Time (hours)",
                    yaxis_title="Absolute percentage error (%)",
                    template="plotly_white"
                )

                st.plotly_chart(
                    fig_error,
                    use_container_width=True
                )

# ============================================================
# PRACTICAL SETTLEMENT COMPLETION CRITERION
# ============================================================

st.header("D. Practical Settlement Completion")

st.markdown("""
The model approaches an asymptotic settlement value. It does not
generally predict an absolute time at which settlement becomes zero.
A practical completion criterion can instead be defined by a
user-selected settlement-rate threshold.
""")

completion_threshold = st.number_input(
    "Settlement-rate threshold (mm/day)",
    min_value=0.000001,
    value=0.001,
    format="%.6f"
)

completion_rows = []

for mass in all_loads:

    settlement_mm = model_results[mass]["total_m"] * 1000

    time_days = time_hours / 24

    rate = np.gradient(settlement_mm, time_days)

    indices = np.where(
        np.abs(rate) <= completion_threshold
    )[0]

    completion_time = np.nan

    # Require the threshold to remain satisfied thereafter
    for idx in indices:

        if np.all(
            np.abs(rate[idx:]) <= completion_threshold
        ):
            completion_time = time_days[idx]
            break

    completion_rows.append({
        "Load (kg)": mass,
        "Threshold (mm/day)": completion_threshold,
        "Estimated practical completion (days)": completion_time
    })

completion_df = pd.DataFrame(completion_rows)

st.dataframe(
    completion_df,
    use_container_width=True
)

# ============================================================
# EXCEL EXPORT
# ============================================================

st.header("E. Excel Report Generation")

def create_excel_report():

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        geometry_data.to_excel(
            writer,
            sheet_name="Geometry",
            index=False
        )

        summary_df.to_excel(
            writer,
            sheet_name="Settlement Summary",
            index=False
        )

        time_series_df.to_excel(
            writer,
            sheet_name="Time Series",
            index=False
        )

        completion_df.to_excel(
            writer,
            sheet_name="Completion",
            index=False
        )

        if not experimental_df.empty:
            experimental_df.to_excel(
                writer,
                sheet_name="Experimental Data",
                index=False
            )

        if not validation_df.empty:

            validation_df.to_excel(
                writer,
                sheet_name="Validation Results",
                index=False
            )

            metrics_df.to_excel(
                writer,
                sheet_name="Validation Metrics",
                index=False
            )

        # Input parameters
        input_rows = []

        input_rows.extend([
            ["Column diameter (m)", diameter],
            ["Column height (m)", total_height],
            ["Waste thickness total (m)", waste_total],
            ["Gravel thickness total (m)", gravel_total],
            ["Pipe diameter (m)", pipe_diameter],
            ["Number of pipes", number_of_pipes],
            ["Pipe length (m)", pipe_length],
            ["Perforation diameter (mm)", perforation_diameter],
            ["Perforations per pipe", number_of_holes],
            ["Radial conductivity Kr (m/s)", Kr],
            ["Vertical conductivity Kz (m/s)", Kz],
            ["Effective porosity", porosity],
            ["Leachate volume (L)", leachate_volume],
            ["Load plate diameter (m)", plate_diameter],
            ["Analysis duration (years)", analysis_years]
        ])

        for i, p in enumerate(layer_parameters):

            for key, value in p.items():
                input_rows.append([
                    f"Layer {i+1} - {key}",
                    value
                ])

        pd.DataFrame(
            input_rows,
            columns=["Input Parameter", "Value"]
        ).to_excel(
            writer,
            sheet_name="Model Inputs",
            index=False
        )

        # Basic formatting
        workbook = writer.book

        for sheet in workbook.worksheets:

            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions

            for cell in sheet[1]:
                cell.font = Font(
                    bold=True,
                    color="FFFFFF"
                )
                cell.fill = PatternFill(
                    start_color="1F4E78",
                    end_color="1F4E78",
                    fill_type="solid"
                )

            for column_cells in sheet.columns:

                max_length = max(
                    len(str(cell.value or ""))
                    for cell in column_cells
                )

                sheet.column_dimensions[
                    column_cells[0].column_letter
                ].width = min(max_length + 3, 35)

        # Native Excel settlement chart
        ws = workbook["Time Series"]

        chart = LineChart()
        chart.title = "Total Settlement vs Time"
        chart.style = 13
        chart.y_axis.title = "Settlement (mm)"
        chart.x_axis.title = "Time (days)"

        # Columns: Time_days, Load_kg, etc.
        # Total settlement is column 9.
        data = Reference(
            ws,
            min_col=9,
            min_row=1,
            max_row=ws.max_row
        )

        categories = Reference(
            ws,
            min_col=2,
            min_row=2,
            max_row=ws.max_row
        )

        chart.add_data(
            data,
            titles_from_data=True
        )

        chart.set_categories(categories)

        workbook["Time Series"].add_chart(
            chart,
            "L2"
        )

    output.seek(0)

    return output


if st.button("Generate Excel Report", type="primary"):

    excel_file = create_excel_report()

    st.download_button(
        label="Download TLM Settlement and Validation Report",
        data=excel_file,
        file_name="TLM_Settlement_Validation_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

# ============================================================
# SCIENTIFIC LIMITATIONS
# ============================================================

st.header("F. Model Assumptions and Limitations")

st.warning("""
1. The present settlement formulation uses a Cc-based compression
   equation and a one-dimensional Terzaghi consolidation approximation.

2. Immediate compression is represented as a user-defined fraction
   of the Cc-based mechanical compression. It is not an independently
   calculated elastic settlement.

3. Secondary compression and biological settlement are optional
   phenomenological components.

4. Hydraulic conductivity, pipe geometry, porosity and leachate
   volume are recorded but are not currently coupled to a pore-pressure
   or axisymmetric hydraulic-flow solver.

5. Initial effective stress is entered manually. It should be
   established from the actual stress state, including overburden,
   surcharge and pore pressure, as appropriate.

6. Default material parameters are illustrative placeholders.
   Replace them with laboratory-measured properties.

7. The validation module compares predictions against observations.
   It does not automatically calibrate model parameters.

8. A high R² alone does not establish model validity. Interpret
   MAE, RMSE, bias, residual trends, sample size and experimental
   uncertainty together.
""")

st.success("TLM analysis and experimental validation module completed.")
