# Simulink Model Architecture — Immersion Cooling (ML Layer + PID Controller)

## Overview

The script [`build_immersion_simulink.m`](build_immersion_simulink.m) programmatically constructs the full Simulink model (`immersion_cooling_ml_pid.slx`) using native Simulink blocks and embedded MATLAB Function blocks, ensuring zero version-incompatibility issues across MATLAB R2020b–R2025b.

## Closed-Loop Block Diagram

```mermaid
flowchart LR
    CLK["Sim_Clock (t)"] --> WLG["Workload_Ambient_Gen\nQ_IT(t), T_amb(t), Q_future"]
    SP["Tb_Setpoint (40 C)"] --> SUM_E(("Temp_Error\ne = Tb - Tsp"))
    WLG --> ML["ML_Predictive_Layer\nFeedforward m_ff(t)"]
    SUM_E --> PID["PID_Controller\nClamping Anti-Windup"]
    ML --> SUM_U(("Control_Sum\nm_cmd = m_ff + u_PID"))
    PID --> SUM_U
    SUM_U --> SAT["Pump_Flow_Limits\n[0.20, 2.50] kg/s"]
    SAT --> SAFE["Safety_Interlock\nHard Trip: Tj>=82C or Tb>=52C"]
    SAFE --> PLANT["Immersion_Thermal_ODE\n3-State Coupled Plant"]
    WLG --> PLANT
    PLANT --> INT["State_Integrator\nX = [Tj; Tb; Thx]"]
    INT --> DEMUX["State_Demux"]
    DEMUX -->|Tj| SAFE
    DEMUX -->|Tb| SAFE
    DEMUX -->|Tb| ML
    DEMUX -->|Tb| SUM_E
    DEMUX --> SCOPE1["Scope_Temperatures"]
    SAFE --> KPI["Power_PUE_KPI"]
    PLANT -->|Q_rej| KPI
    WLG -->|Q_IT| KPI
    KPI --> SCOPE2["Scope_Flow_PUE"]
```

## Signal & Subsystem Dictionary

| Block Name | Inputs | Outputs | Governing Equations / Role |
|---|---|---|---|
| `Workload_Ambient_Gen` | `t_sec` | `Q_IT`, `T_amb`, `Q_future_proxy` | 24-hour diurnal + 3 AI/GPU burst profiles (up to 64 kW) and ambient temperature swing (20–34.5 °C). |
| `ML_Predictive_Layer` | `Q_IT`, `T_amb`, `Q_future_proxy`, `T_b` | `m_ff` | Nonlinear predictive feedforward flow $\dot{m}_{ff} = \hat{Q}_{IT}/(c_p \Delta T_{\text{target}})$ with ambient & thermal margin compensation. |
| `PID_Controller` | `e = T_b - T_b_sp` | `u_PID` | Reverse-acting PID ($K_p=0.28, K_i=0.0018, K_d=8.5, N=0.05$) with clamping anti-windup. |
| `Safety_Interlock` | `m_cmd`, `T_j`, `T_b` | `m_safe` | Deterministic safety override: forces $\dot{m}=2.50\text{ kg/s}$ if $T_j \ge 82^\circ\text{C}$ or $T_b \ge 52^\circ\text{C}$. |
| `Immersion_Thermal_ODE` | `Q_IT`, `T_amb`, `m_dot`, `X` | `dX`, `Q_rej` | 3-state thermodynamic plant: silicon die $T_j$, dielectric bath $T_b$, CDU plate heat exchanger $T_{hx}$, with $h(\dot{m}) \propto \dot{m}^{0.8}$ and $\varepsilon$-NTU HX. |
| `Power_PUE_KPI` | `m_dot`, `Q_rej`, `Q_IT` | `P_cool_kw`, `pue` | Affinity-law pump power ($\propto \dot{m}^3$), dry-cooler fan power, and instantaneous PUE. |

## How to Run in MATLAB / Simulink

```matlab
cd('datacenter cooling/immersion_cooling/simulink');
run_simulink_comparison;
```
