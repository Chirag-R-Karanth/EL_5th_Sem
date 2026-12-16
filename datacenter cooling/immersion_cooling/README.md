# Immersion Cooling with ML Predictive Layer & PID Controller

> **Branch:** `immersion` | **Project:** Data Center Cooling (`EL_5th_Sem`)  
> **Scope:** Unified MATLAB, Simulink, R Mathematical Analysis, and Interactive Python Animation suite for single-phase & two-phase dielectric immersion cooling of high-density (40–65 kW) AI/HPC server racks.

---

## Visual Overview

### 1. How Immersion Cooling Is Built & Operates (Step-by-Step Animation)
![Immersion Cooling Build & Convection Flow Animation](python_visuals/outputs/immersion_build_and_flow.gif)

### 2. Live ML + PID Closed-Loop Control Cockpit Animation
![ML + PID Control Animation](python_visuals/outputs/ml_pid_control_animation.gif)

### 3. System Blueprint, Thermal Atlas & Control Stability
| System Blueprint & BOM | 6-Panel Thermal & Control Atlas |
|---|---|
| ![Blueprint](python_visuals/outputs/fig_01_system_blueprint_and_bom.png) | ![Atlas](python_visuals/outputs/fig_02_control_and_thermal_atlas.png) |

| Bode, Nyquist & Sensitivity Stability | Dielectric Fluids & Air-Cooled Uniformity |
|---|---|
| ![Stability](python_visuals/outputs/fig_03_bode_nyquist_stability.png) | ![Fluids](python_visuals/outputs/fig_04_fluid_and_air_comparison.png) |

![ML Diagnostics and 3D Thermal Surface](python_visuals/outputs/fig_05_ml_diagnostics_and_3d_surface.png)

> **Interactive Dashboard:** Open [`python_visuals/outputs/immersion_interactive_dashboard.html`](python_visuals/outputs/immersion_interactive_dashboard.html) in any browser for interactive zooming, hovering, and a rotatable 3D thermal operating surface $T_j(Q_{\text{IT}}, \dot{m})$.

---

## Repository Structure (`datacenter cooling/immersion_cooling/`)

```text
immersion_cooling/
├── README.md                                  # This visual guide & technical summary
├── matlab/
│   ├── immersion_params.m                     # Unified physical parameters (EC-100, Mineral Oil, Novec 7100)
│   ├── train_ml_thermal_layer.m               # Pure-MATLAB MLP + Ridge predictor (chronological 70/15/15 split)
│   └── immersion_cooling_main.m               # Master 24h Fixed vs PID vs ML+PID + Bode/Nyquist + 5 figures
├── simulink/
│   ├── build_immersion_simulink.m             # Programmatically builds immersion_cooling_ml_pid.slx
│   ├── run_simulink_comparison.m              # Executes Simulink model & plots logged Timeseries
│   └── SIMULINK_ARCHITECTURE.md               # Mermaid block diagram & signal/subsystem dictionary
├── r_analysis/
│   ├── 01_thermodynamic_and_heat_transfer_math.R  # Re, Pr, Nu, Bi, R_tot, epsilon-NTU, Rohsenow/Zuber CHF, Air vs Immersion
│   ├── 02_control_theory_ml_pid_analysis.R        # Linearized Jacobian (A,B,C), poles, Bode, Nyquist, S/T, ML+PID ODEs
│   ├── immersion_math_report.Rmd                  # Knittable R Markdown mathematical report (HTML/PDF)
│   ├── figures/                                   # R-generated plots
│   └── tables/                                    # R-generated CSV tables
└── python_visuals/
    ├── 01_how_to_build_immersion_tank_animation.py  # Interactive 6-stage build & convection animation (+ GIF export)
    ├── 02_ml_pid_live_control_animation.py          # Interactive Kp/Ki/Kd/Setpoint/ML-toggle control cockpit (+ GIF export)
    ├── 03_complete_visual_dashboard_generator.py    # Trains sklearn MLP, generates 5 PNGs + interactive Plotly HTML
    └── outputs/                                     # Pre-rendered GIFs, PNGs, HTML dashboard, KPI CSV
```

---

## Unified Mathematical Model

All four environments (**MATLAB**, **Simulink**, **R**, and **Python**) implement the exact same 3-state coupled thermodynamic plant for a 42U single-phase dielectric immersion tank ($V_f = 650\text{ L}$, $Q_{\text{IT,nom}} = 40\text{ kW}$, peak bursts up to $64\text{ kW}$):

1. **Server Silicon Die / Junction ($T_j$):**
   $$C_j \frac{dT_j}{dt} = Q_{\text{IT}}(t) - \frac{T_j - T_b}{R_{jc} + \left[h_0 (\dot{m}/\dot{m}_0)^{0.8} A_s\right]^{-1}}$$
2. **Bulk Dielectric Bath ($T_b$):**
   $$C_b \frac{dT_b}{dt} = \frac{T_j - T_b}{R_{\text{tot}}(\dot{m})} - \dot{m} c_p (T_b - T_{hx}) - U_{\text{loss}} A_{\text{tank}} (T_b - T_{\text{amb}})$$
3. **CDU Plate Heat Exchanger Return ($T_{hx}$):**
   $$C_{hx} \frac{dT_{hx}}{dt} = \dot{m} c_p (T_b - T_{hx}) - \varepsilon(\dot{m}) \dot{m} c_p (T_b - T_{cw}), \qquad \varepsilon(\dot{m}) = 1 - e^{-UA_{hx}/(\dot{m} c_p)}$$
4. **ML Predictive Layer + Anti-Windup PID Controller:**
   $$\dot{m}_{ff}(t) = \frac{\hat{Q}_{\text{IT}}(t + 10\text{ min})}{c_p \Delta T_{\text{target}}}, \qquad \dot{m}(t) = \text{clip}\!\left(\dot{m}_{ff}(t) + \alpha(t) K_p e + K_i \int e\,dt + \alpha(t) K_d \dot{e}_f,\; 0.20,\; 2.50\right)$$
   gated by a deterministic **Safety Interlock** forcing $\dot{m} = 2.50\text{ kg/s}$ if $T_j \ge 82^\circ\text{C}$ or $T_b \ge 52^\circ\text{C}$.

---

## How to Run Each Component

### MATLAB & Simulink
```matlab
% 1. Run full MATLAB simulation, ML training & 5 figures:
cd('datacenter cooling/immersion_cooling/matlab');
immersion_cooling_main;

% 2. Build & run the Simulink model (immersion_cooling_ml_pid.slx):
cd('../simulink');
run_simulink_comparison;
```

### R Mathematical Analysis
```bash
cd "datacenter cooling/immersion_cooling/r_analysis"
Rscript 01_thermodynamic_and_heat_transfer_math.R
Rscript 02_control_theory_ml_pid_analysis.R
# Or knit immersion_math_report.Rmd in RStudio
```

### Interactive Python Animations & Dashboard
```bash
pip install numpy scipy pandas matplotlib scikit-learn plotly pillow
cd "datacenter cooling/immersion_cooling/python_visuals"

# Interactive GUI animations (with live sliders, fluid selector & ML toggle):
python 01_how_to_build_immersion_tank_animation.py
python 02_ml_pid_live_control_animation.py

# Regenerate all GIFs, high-res PNGs, and interactive Plotly HTML dashboard:
python 01_how_to_build_immersion_tank_animation.py --export-gif
python 02_ml_pid_live_control_animation.py --export-gif
python 03_complete_visual_dashboard_generator.py
```

---

## Evidence & Modelling Note
Consistent with the repository's methodology guardrails, the immersion cooling workload and telemetry are synthetic physics-based simulations (not metered facility savings). The air-cooled spatial profile in Figure 4 uses the repository's measured Zenodo rack-exhaust table (`datacenter cooling/results/tables/rack_exhaust_comparison.csv`) for contextual comparison.
