import streamlit as st
import numpy as np
import tensorflow as tf
tf.compat.v1.reset_default_graph() 
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
import warnings
from datetime import timedelta
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import keras
import sys


def compute_geometry(Mfuel, Ffuel, Fstruct, Porosity, Rflat, Alpha):
    Pi = 4.0 * np.arctan(1.0)
    Mcorium = Mfuel * Ffuel * (1 + Fstruct)
    Vdebris = Mcorium / 7300.0 / (1.0 - Porosity)
    Rcav, Hcav, Hwater = 4.4, 5.0, 5.0
    Rlow, Hlow = 3.35, 1.0
    alpha = Alpha * Pi / 180.0
    tana = np.tan(alpha)

    V1 = Pi / 3.0 * tana * (Rlow**3 - Rflat**3)
    V2 = V1 + Pi * Hlow * Rlow**2
    V3 = V2 - V1 + Pi / 3.0 * tana * (Rcav**3 - Rflat**3)

    if Vdebris < V1:
        R = (Rflat**3 + 3.0 * Vdebris / (Pi * tana))**(1.0/3.0)
        H = tana * (R - Rflat)
        rDebris = [0.0, R, Rflat, 0.0]
        zDebris = [0.0, 0.0, H, H]
    elif Vdebris < V2:
        Vcyl = Vdebris - V1
        Hcyl = Vcyl / (Pi * Rlow**2)
        Hcon = tana * (Rlow - Rflat)
        H = Hcyl + Hcon
        rDebris = [0.0, Rlow, Rlow, Rflat, 0.0]
        zDebris = [0.0, 0.0, Hcyl, H, H]
    elif Vdebris < V3:
        Vcon = Vdebris - Pi * Hlow * Rlow**2
        R = (Rflat**3 + 3.0 * Vcon / (Pi * tana))**(1.0/3.0)
        Hcon = tana * (R - Rflat)
        H = Hlow + Hcon
        rDebris = [0.0, Rlow, Rlow, R, Rflat, 0.0]
        zDebris = [0.0, 0.0, Hlow, Hlow, H, H]
    else:
        Vcyl = Vdebris - V3
        Hcyl = Vcyl / (Pi * Rcav**2) + Hlow
        Hcon = tana * (Rcav - Rflat)
        H = Hcyl + Hcon
        rDebris = [0.0, Rlow, Rlow, Rcav, Rcav, Rflat, 0.0]
        zDebris = [0.0, 0.0, Hlow, Hlow, Hcyl, H, H]

    return rDebris, zDebris

def plot_geometry(rDebris, zDebris):
    fig, ax = plt.subplots(figsize=(4, 4))
    
    # Set the background color to blue
    ax.set_facecolor('lightblue')
    

    # Adding the "Wasser" background as a label in the legend
    ax.fill_betweenx([0, 5], 0, 4.4, color='lightblue', alpha=0.5, label='Water')
        # Plot the debris shape
    ax.fill(rDebris, zDebris, facecolor='red', alpha=0.5, edgecolor='black', label='Debris Bed')
    
    # Define the block region (example: between r = 1.0 and r = 2.0)
    block_start = 3.35  # ['3.35', ' 4.4', ' 4.4', ' 3.35']
    block_end = 4.4
    ax.fill_betweenx(
        [0, 1], block_start, block_end, color='grey', alpha=0.9, label='Structural Block'
    )

    
    # Set plot limits
    ax.set_xlim(0, 4.4)
    ax.set_ylim(0, 5)
    
    # Labels and grid
    ax.set_xlabel("R (m)")
    ax.set_ylabel("Z (m)")
    ax.set_aspect("equal")
    ax.grid(True)

    # Adding a legend
    ax.legend()

    return fig


# Suppress the feature name warning
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

@st.cache_resource
def load_models():

    base_dir = os.path.join(os.path.dirname(__file__), "models_saved")
    models = []

    for i in range(1, 6):  # adjust based on your model numbers
        path = os.path.join(base_dir, f"model_new_model_{i}")
        if os.path.exists(path):
            try:
                models.append(tf.keras.models.load_model(path, compile=False))
            except Exception as e:
                st.warning(f"Failed to load model {path}: {e}")
        else:
            st.warning(f"Model folder not found: {path}")

    if not models:
        st.error("No models found in models_saved!")
    return models

def load_classifier():
    # Load the saved model
    return joblib.load("OptimizedVotingClassifier.pkl")


@st.cache_resource
def load_scaler_X():
    return joblib.load("MinMax_scaler_X_Classification.pkl")


# =============================================================================
# ENERGY PINN ENSEMBLE — constants and loader
# These MUST match the training pipeline exactly (baseline_data_pipeline.py)
# =============================================================================
E_0 = 2.983915e11                 # J  — max analytical Ep(t=0), training set
P_0 = 3.781024e7                  # W  — max pow_precal, training set
T_0 = E_0 / P_0                   # s  — characteristic time (~7892 s)
THERMAL_POWER = 3.84e9            # W  — nominal thermal power (COCOMO XML)

# order MUST match STATIC_PARAM_RANGES key order from the training pipeline
ENERGY_PARAM_RANGES = [
    ("Psys",      0.11e6, 0.5e6),   # Pa
    ("Ffuel",     0.5,    1.0),
    ("Porosity",  0.25,   0.5),
    ("Dparticle", 0.001,  0.005),   # m
    ("Alpha",     15.0,   45.0),    # deg
    ("Rflat",     0.0,    2.0),     # m
    ("Tbed",      400.0,  1700.0),  # K
    ("Decay",     0.003,  0.01),    # fraction
    ("Fstruct",   0.25,   2.0),
]

ENERGY_OUTPUT_LABELS = [
    r"$E_{pd}$  [MW]", r"$Q_{si}$  [MW]",
    r"$Q_{sg}$  [MW]", r"$Q_{sl}$  [MW]",
]


def build_energy_model():
    """Rebuild the exact architecture used in training (Model A):
    Input(11) -> Dense[256,256,256,128] tanh -> Dense(4) linear."""
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(11,)),
        tf.keras.layers.Dense(256, activation="tanh"),
        tf.keras.layers.Dense(256, activation="tanh"),
        tf.keras.layers.Dense(256, activation="tanh"),
        tf.keras.layers.Dense(128, activation="tanh"),
        tf.keras.layers.Dense(4),
    ])
    return m


def _load_weights_from_h5(model, path):
    """
    Assign weights saved by the subclassed training model
    (save_weights -> groups hidden_layers/dense..dense_3 + layers/dense_4)
    into the plain Sequential rebuilt here. Order is preserved.
    """
    import h5py
    keys = [
        "hidden_layers/dense",   "hidden_layers/dense_1",
        "hidden_layers/dense_2", "hidden_layers/dense_3",
        "layers/dense_4",
    ]
    with h5py.File(path, "r") as f:
        for layer, key in zip(model.layers, keys):
            kernel = f[f"{key}/vars/0"][...]
            bias   = f[f"{key}/vars/1"][...]
            layer.set_weights([kernel, bias])
    return model


@st.cache_resource
def load_energy_ensemble(variant="pinn", n_members=3):
    """Load the 3-member energy ensemble from ./energy_models/."""
    base = os.path.join(os.path.dirname(__file__), "energy_models")
    members = []
    for i in range(n_members):
        path = os.path.join(base, f"{variant}_member{i}.weights.h5")
        if not os.path.exists(path):
            st.warning(f"Energy weights not found: {path}")
            continue
        try:
            m = build_energy_model()
            _load_weights_from_h5(m, path)
            members.append(m)
        except Exception as e:
            st.warning(f"Failed to load {path}: {e}")
    return members


def build_energy_input(user_inputs_SI, times_s):
    """
    Construct the (N, 11) input matrix for the energy models.

    user_inputs_SI : list of 9 slider values ALREADY converted to SI
                     (Pa, m, fraction) in slider order — which matches
                     the training pipeline order.
    times_s        : array of physical times in seconds.

    Feature layout (must match training): [time*, static(9), pow*]
      time*  = t / T_0                      (NOT /7200 — that is the
                                             quench-time model's scaling)
      static = min-max via physical bounds  (NOT the classifier scaler)
      pow*   = (3.84e9 * Decay * Ffuel) / P_0
    """
    static_star = np.array([
        (val - lo) / (hi - lo)
        for val, (_, lo, hi) in zip(user_inputs_SI, ENERGY_PARAM_RANGES)
    ], dtype=np.float32)

    Ffuel = user_inputs_SI[1]
    Decay = user_inputs_SI[7]
    pow_star = (THERMAL_POWER * Decay * Ffuel) / P_0

    n = len(times_s)
    X = np.zeros((n, 11), dtype=np.float32)
    X[:, 0]    = np.asarray(times_s) / T_0
    X[:, 1:10] = static_star
    X[:, 10]   = pow_star
    return X


def scaler_y(value):
    value =  np.log1p(value)
    return value

def inverse_scaler_y(value):
    value = np.expm1(value)
    return value

models = load_models()
scaler_X = load_scaler_X()


# Use feature names directly from the scaler
param_names = scaler_X.feature_names_in_.tolist()


# Manually define descriptions and limits
descriptions = [
    "System pressure [MPa]",
    "Ratio of the mass of fuel relocated from the reactor pressure vessel to the total mass of the fuel [-]",
    "Porosity of the packed bed [-]",
    "Mean particle diameter [mm]",
    "Angle of repose of the packed bed [°]",
    "Upper radius of the truncated cone [m]",
    "Initial temperature of the dry packed bed [K]",
    "Ratio of the decay heat to the thermal power during nominal operation [%]",
    "Ratio of the mass of relocated cladding and structural material to the mass of fuel relocated from the reactor pressure vessel [-]"
]

min_vals = [0.11, 0.5, 0.25, 1.0, 15.0, 0.0, 400.0, 0.3, 0.25]
max_vals = [0.5, 1.0, 0.5, 5.0, 45.0, 2.0, 1700.0, 1, 2.0]

#Hedder 
st.markdown("---")
#Hedder 

# add picture
st.image("Logo_long.png", width=300) 
# add picture
st.markdown("---")
st.title("Debris Bed AI V3.0")

st.markdown("""
### ℹ️ Instructions
This app predicts the quench or melting time and the energy propertiesof a debris bed formed in a severe accident in a light water reactor.
- Use the sliders on the left side to adjust the parameters of the debris bed.  
- The geometry will automatically update and be displayed on the right.  
- If a definitive conclusion can be reached, the application will calculate a live prediction of the quench or melting time using AI models.
- The predicton of the energy properties of the debris bed is also provided, including the energy released by the debris bed and the heat fluxes to the surrounding structures.
""")

with st.expander("🛠️ More Help & Background Information"):
    st.markdown("""
- The predictions are based on an ensemble of multiple neural networks.
- Input values are automatically normalized before being fed into the AI model.
- If quenching or melting is predicted by the classifier, the NN is informed and the expected quench/melting time is calculated.
- The prediction uncertainty is derived from the variation across all model results.
- The visualization shows both the geometric arrangement of the debris bed and the prediction plot.
- The app was developed for demonstration purposes does not provide safety-relevant assessments.

For questions or feedback, please contact the development team.
""")
st.markdown("---")


# Setup layout with two columns
col1, col2 = st.columns([2, 3])  # Left column (1 part) and right column (2 parts)

# Left column for parameter sliders
with col1:
   

    # Build sliders with manually defined parameters
    user_inputs = []
    st.markdown("### Input parameters of the debris bed:")
    st.markdown("---")
    for i in range(len(param_names)):

        # Show slider in real-world units
        val = st.slider(
            label=f"{descriptions[i]}",  # (`{param_names[i]}`)",
            min_value=float(min_vals[i]),
            max_value=float(max_vals[i]),
            value=(min_vals[i] + max_vals[i]) / 2,
            key=f"slider_{i}",
            format="%.2g"  # 2 significant figures
        )

        user_inputs.append(val)

        
        #st.caption(f"Skalierter Wert: {scaled_val:.2f}")
#apply min-max scaling
#multiply the pressure by 1000000 to convert from MPa to Pa
user_inputs[0] = user_inputs[0] * 1e6  # Convert MPa to Pa
user_inputs[3] = user_inputs[3] / 1000.0  # Convert mm to m
user_inputs[7] = user_inputs[7] /100.0  # Convert percentage to fraction
user_inputs_scaled = scaler_X.transform([user_inputs])[0] #????? this fucked up the function -check it
# Right column for geometry plot and prediction output
with col2:
    # Compute geometry based on user inputs
    Ffuel = st.session_state["slider_1"]
    Porosity = st.session_state["slider_2"]
    Alpha = st.session_state["slider_4"]
    Rflat = st.session_state["slider_5"]
    Fstruct = st.session_state["slider_8"]

    Mfuel = 136000.0  # Fixed value for fuel mass, or add a slider if needed
    rDebris, zDebris = compute_geometry(Mfuel, Ffuel, Fstruct, Porosity, Rflat, Alpha)

    # Plot geometry
    fig = plot_geometry(rDebris, zDebris)
    st.markdown("### Geometry of the Debris Bed:")
    st.pyplot(fig)
    st.markdown("---")
    # ------------------------------------------------------------------------------
    # Load classifier model
    classifier = load_classifier()
    print(classifier.predict([user_inputs_scaled]))
    prediction = classifier.predict([user_inputs_scaled])[0]
    probabilities = classifier.predict_proba([user_inputs_scaled])
    certainty = np.max(probabilities)
    predicted_class = np.argmax(probabilities)
    certainty_percent = int(certainty * 100)
    # Display in Streamlit
    #st.markdown(f"#### Predicted Class: {predicted_class} (Certainty: {certainty_percent}%)")
    if prediction == 1:
        st.markdown(f"### ♨️ Debris bed quenches (Certainty: {certainty_percent}%)")
        st.markdown("### ⏳ Predicted Quench Time:")
    elif prediction == 0:
        st.markdown(f"### 🌡️ Debris bed will remelt (Certainty: {certainty_percent}%)")
        st.markdown("### ⏳ Predicted time until melting:")
    elif prediction == 2:
        st.markdown(f"### 🤔 Inconclusive (Certainty: {certainty_percent}%) ")
        st.markdown("### ⏳ A definitive answer cannot be reached after 2 hours.")

    if prediction in (0, 1):
        if not models:
            st.info("No Keras models found (model_*.keras). Skipping time prediction.")
        else:
            # Augment input with class flag as in training
            cls = [0, 1] if prediction == 1 else [1, 0]

            # Input vorbereiten und Vorhersagen durchführen
            input_array = np.array(user_inputs_scaled).reshape(1, -1)

            # convert cls to shape (1,2) and concatenate
            cls_array = np.array(cls).reshape(1, -1)
            input_array = np.concatenate([input_array, cls_array], axis=1)
            #print the input shape and values


            predictions = [model.predict(input_array)[0][0] for model in models]
           
            avg = inverse_scaler_y(np.mean(predictions))
            
            #print("Raw Predictions:", predictions)
            if predictions and len(predictions) > 0:
                avg = np.mean(predictions)
                scaled_avg = inverse_scaler_y([[avg]])[0][0]
                
                #scale each prediction to real units
                real_preds = inverse_scaler_y(np.array(predictions).reshape(-1, 1)).flatten()
                # Compute mean and standard deviation in real units
                avg_real = np.mean(real_preds)
                std_real = np.std(real_preds)
                # time format
                try:
                    predicted_duration = timedelta(seconds=float(scaled_avg))
                    uncertainty_duration = timedelta(seconds=float(std_real))

                    def format_timedelta(td):
                        total_seconds = int(td.total_seconds())
                        hours, remainder = divmod(total_seconds, 3600)
                        minutes, seconds = divmod(remainder, 60)
                        return f"{hours}h {minutes}m {seconds}s"

                    st.markdown(f"## {format_timedelta(predicted_duration)}")
                    #st.caption(f"Vorhersage der Quenchzeit: {scaled_avg:.2f} Sekunden")
                    st.markdown(f"### Uncertainty: {format_timedelta(uncertainty_duration)}")
                    with st.expander("What is Uncertainty?"):
                        st.markdown("""
                        The uncertainty in the predictions comes from several sources, including:
                        - **Model variations**: Different models may respond to the same input data in different ways.
                        - **Data uncertainty**: Variations and inaccuracies in the input data, such as measurement errors or incomplete data.
                        - **Stochastic processes**: Random fluctuations caused by the intrinsic nature of the system dynamics.
                        
                        The uncertainty is calculated using the **standard deviation** of the models' predictions.  
                        This indicates how much the models vary in their outputs and thus provides an estimate of the uncertainty of the ensemble prediction.
                        """)
                    #-----------------------------------------------------------
                    # ENERGY PREDICTIONS 2x2 grid
                    #-----------------------------------------------------------
                    st.markdown("### Energy Predictions:")
                    with st.expander("What are Energy Predictions?"):
                        st.markdown("""
                        The energy predictions provide insights into the energy properties of the debris bed, including:
                        - **$E_{pd}$**: Is the change in totoal internal energy of the debris bed over time.
                        - **$Q_{si}$**: Is the heat flux from the debris bed to the phase change.
                        - **$Q_{sg}$**: Is the heat flux from the debris bed to the surrounding gas.
                        - **$Q_{sl}$**: Is the heat flux from the debris bed to the surrounding liquid.
                        These predictions are based on an ensemble of neural networks trained to model the energy dynamics of the debris bed. The predictions are provided with uncertainty estimates derived from the variation across the ensemble members. 
                        """)
                    energy_members = load_energy_ensemble(variant="pinn")

                    if not energy_members:
                        st.info("No energy models found in ./energy_models/ "
                                "— skipping energy predictions.")
                    else:
                        # times from 0 to predicted duration in 10 equal steps
                        energy_times = np.linspace(
                            0, predicted_duration.total_seconds(), 20)

                        # correct 11-feature input for the energy models
                        # (user_inputs is already converted to SI above)
                        X_energy = build_energy_input(user_inputs, energy_times)

                        # predict with every ensemble member: (M, 20, 4)
                        preds = np.stack([
                            m.predict(X_energy, verbose=0)
                            for m in energy_members
                        ])

                        # dimensionless -> MW
                        preds_MW = preds * P_0 * 1e-6

                        mean_MW = preds_MW.mean(axis=0)      # (10, 4)
                        std_MW  = preds_MW.std(axis=0)       # (10, 4)

                        # 2x2 grid: epd, qsi, qsg, qsl — mean ± 2σ error bars
                        fig_e, axes_e = plt.subplots(2, 2, figsize=(9, 6))
                        for j, ax_e in enumerate(axes_e.flatten()):
                            ax_e.errorbar(
                                energy_times, mean_MW[:, j],
                                yerr=2 * std_MW[:, j],
                                fmt="o-", lw=1.2, markersize=4,
                                capsize=3, color="#0072B2",
                                ecolor="#E69F00", elinewidth=1.0,
                            )
                            ax_e.set_title(ENERGY_OUTPUT_LABELS[j],
                                           fontsize=10)
                            ax_e.set_xlabel("Time  [s]", fontsize=9)
                            ax_e.set_ylabel(ENERGY_OUTPUT_LABELS[j],
                                            fontsize=9)
                            ax_e.tick_params(labelsize=8)
                            ax_e.grid(True, lw=0.3, alpha=0.4)
                        fig_e.suptitle(
                            "PINN ensemble energy predictions  |  "
                            "error bars = ±2σ (95% CI)", fontsize=11)
                        fig_e.tight_layout()
                        st.pyplot(fig_e)

                except Exception as e:
                    st.error(f"Time/energy prediction failed: {e}")
                
                    
        
                    



# --- Footer ---
st.markdown("---")
st.markdown("""
<div style='text-align: center; font-size: 0.9em;'>
    <strong>Developed by:</strong> Jasmin Joshi-Thompson, University of Stuttgart, Institute for Nuclear Energy and Energy Systems (IKE), 2025 <br>
    <strong>Contact:</strong> Jasmin.Joshi-Thompson@ike.uni-stuttgart.de <br>
    <strong>Version:</strong> 3.0 – Last updated: July 2026<br><br>
    <em>This app uses AI models for live prediction of quench and melting times and energy dynamics.</em><br>
</div>
""", unsafe_allow_html=True)

# Add the expander for the reference information
with st.expander("Note"):
    st.markdown("""
    This AI model was pre-trained with simulation data from **COCOMO** (Corium Coolability Model),  
    based on work published at the **NENE Conference 2025** [1], following the work from **NENE 2024** [2].  
    The simulation data was validated against experimental data from the **FLOAT test facility** [3].  
    COCOMO was developed at the **Institute for Nuclear Energy and Energy Systems (IKE)** at the **University of Stuttgart** [4].
    
    **References:**
                
    [1] Joshi-Thompson, J., Buck, M., and Starflinger, J.,“Hybrid classification-regression neural network for predicting coolability outcomes in exvessel
    debris bed scenarios,” Proceedings of the International Conference Nuclear Energy for New
    Europe, pp. 165.1–165.8, Sep. 2025.
                
    [2] ---, "Application of AI Methods for Describing the Coolability of Debris Beds Formed in the Late Accident Phase of Nuclear Reactors",  
    *Proceedings of the 33rd International Conference Nuclear Energy for New Europe (NENE 2024)*, Portorož, Slovenia, September 9–12, 2024.

    [3] M. Petroff, R. Kulenovic, and J. Starflinger, "Experimental investigation on debris bed quenching with additional non-condensable gas injection",  
    *Journal of Nuclear Engineering and Radiation Science*, NERS-21-1028, 2022.

    [4] Buck, M., and Pohlner, G., "Ex-Vessel Debris Bed Formation and Coolability – Challenges and Chances for Severe Accident Mitigation",  
    *Proceedings of the International Congress on Advances in Nuclear Power Plants (ICAPP 2016)*, San Francisco, USA, April 17–20, 2016.
    """, unsafe_allow_html=True)