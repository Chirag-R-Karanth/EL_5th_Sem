#!/usr/bin/env python3
"""
02_ml_pid_live_control_animation.py
===================================
Interactive Real-Time ML + PID Immersion Cooling Control Cockpit & Animation.

Compares Fixed Flow vs Classical PID vs ML-Enhanced PID live over a 24-hour
AI/HPC burst workload with:
  - Live animated tank thermal cross-section (bath color + silicon glow + flow)
  - IT Workload & ML 10-min forecast trace
  - Bulk dielectric bath temperature Tb(t) vs 40 C setpoint
  - CPU/GPU Silicon Junction temperature Tj(t) vs 75 C warning / 82 C trip
  - CDU pump flow actuation m_dot(t) & ML feedforward component
  - Live PUE & cumulative cooling energy comparison

Interactive Mode (default):
  Adjust Kp, Ki, Kd, Bath Setpoint, and Toggle ML Layer ON/OFF in real time!

Headless Export Mode (`--export-gif`):
  Exports `outputs/ml_pid_control_animation.gif`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Slider, CheckButtons


def simulate_24h(kp: float = 0.28, ki: float = 0.0018, kd: float = 8.5,
                 t_sp: float = 40.0, use_ml: bool = True) -> dict[str, np.ndarray]:
    """Run coupled 3-state immersion tank ODE for Fixed, PID, and ML+PID."""
    dt = 10.0  # seconds
    t = np.arange(0, 24 * 3600 + dt, dt)
    t_hr = t / 3600.0
    N = len(t)

    # Physical constants (EC-100)
    rho, cp, Vf = 810.0, 2150.0, 0.65
    C_j, C_b, C_hx = 18000.0, rho * Vf * cp, 85000.0
    h0, A_s, R_jc, UA_hx, UA_ls = 650.0, 12.0, 0.00025, 6500.0, 12.0
    Q_nom = 40000.0

    # AI/HPC Workload + Surges + Ambient
    diu = 0.62 + 0.20 * np.sin(2 * np.pi * (t_hr - 8) / 24) + 0.07 * np.sin(2 * np.pi * (t_hr - 16) / 12)
    s1 = 0.48 * np.exp(-0.5 * ((t_hr - 5.5) / 0.55) ** 2)
    s2 = 0.62 * np.exp(-0.5 * ((t_hr - 13.5) / 0.70) ** 2)
    s3 = 0.55 * np.exp(-0.5 * ((t_hr - 20.0) / 0.50) ** 2)
    bst = 0.25 * ((t_hr >= 13.0) & (t_hr <= 14.2)).astype(float)
    Q_IT = Q_nom * np.clip(diu + s1 + s2 + s3 + bst, 0.25, 1.60)
    T_amb = 27.0 + 7.5 * np.sin(2 * np.pi * (t_hr - 9) / 24)

    # 10-min ahead ML forecast (with realistic small prediction residual)
    rng = np.random.default_rng(42)
    shift = int(600 / dt)
    Q_fut = np.roll(Q_IT, -shift)
    Q_fut[-shift:] = Q_IT[-1]
    Q_pred = np.clip(0.92 * Q_fut + 0.08 * Q_IT + rng.normal(0, 650.0, N), 8000.0, 66000.0)

    def run_mode(mode: str) -> dict[str, np.ndarray]:
        Tj = np.zeros(N); Tb = np.zeros(N); Thx = np.zeros(N)
        md = np.zeros(N); mff = np.zeros(N); Pc = np.zeros(N); pue = np.zeros(N)
        Tj[0], Tb[0], Thx[0], md[0] = 54.0, 38.0, 30.0, 1.0
        ie, ef, ep = 0.0, 0.0, 0.0
        N_f, Kb = 0.05, 0.05

        def deriv(tj, tb, thx, q, ta, m):
            mc = max(m, 0.05)
            hc = h0 * (mc ** 0.8)
            rt = R_jc + 1.0 / (hc * A_s)
            qjb = (tj - tb) / rt
            tcw = max(18.0, ta - 4.0)
            eps = 1.0 - np.exp(-UA_hx / (mc * cp))
            qrej = eps * mc * cp * max(0.0, tb - tcw)
            qls = UA_ls * (tb - ta)
            return (q - qjb) / C_j, (qjb - mc * cp * (tb - thx) - qls) / C_b, (mc * cp * (tb - thx) - qrej) / C_hx, qrej

        for i in range(N - 1):
            e = Tb[i] - t_sp
            ad = N_f * dt / (1.0 + N_f * dt)
            ef = (1.0 - ad) * ef + ad * ((e - ep) / dt)
            ep = e

            if mode == "fixed":
                u = 1.65
                mff[i] = 1.65
            elif mode == "pid":
                u_raw = 1.0 + kp * e + ki * ie + kd * ef
                u = float(np.clip(u_raw, 0.20, 2.50))
                ie += (e + Kb * (u - u_raw)) * dt
                mff[i] = 1.0
            else:
                if use_ml:
                    mf = float(np.clip(Q_pred[i] / (cp * 12.0), 0.20, 2.50))
                    gs = 1.0 + 0.35 * max(0.0, (Q_pred[i] - Q_nom) / Q_nom)
                else:
                    mf = 1.0
                    gs = 1.0
                mff[i] = mf
                u_raw = mf + (kp * gs) * e + ki * ie + (kd * gs) * ef
                u = float(np.clip(u_raw, 0.20, 2.50))
                ie += (e + Kb * (u - u_raw)) * dt

            if Tj[i] >= 82.0 or Tb[i] >= 52.0:
                u = 2.50
            md[i] = u

            d1 = deriv(Tj[i], Tb[i], Thx[i], Q_IT[i], T_amb[i], u)
            d2 = deriv(Tj[i] + dt * d1[0], Tb[i] + dt * d1[1], Thx[i] + dt * d1[2], Q_IT[i + 1], T_amb[i + 1], u)
            Tj[i + 1] = Tj[i] + 0.5 * dt * (d1[0] + d2[0])
            Tb[i + 1] = Tb[i] + 0.5 * dt * (d1[1] + d2[1])
            Thx[i + 1] = Thx[i] + 0.5 * dt * (d1[2] + d2[2])

            Pc[i] = 450.0 * (u ** 3) + 0.018 * max(0.0, d1[3]) + 350.0
            pue[i] = 1.0 + Pc[i] / Q_IT[i]

        md[-1], mff[-1], Pc[-1], pue[-1] = md[-2], mff[-2], Pc[-2], pue[-2]
        kwh_cum = np.cumsum(Pc / 1000.0) * (dt / 3600.0)
        return {"Tj": Tj, "Tb": Tb, "Thx": Thx, "md": md, "mff": mff, "Pc": Pc, "pue": pue, "kwh": kwh_cum}

    # Subsample to 144 frames (every 10 min) for snappy animation
    step = max(1, N // 144)
    sl = slice(None, None, step)
    out = {"t_hr": t_hr[sl], "Q_IT": Q_IT[sl] / 1000.0, "Q_pred": Q_pred[sl] / 1000.0, "T_sp": t_sp}
    for m in ("fixed", "pid", "ml_pid"):
        r = run_mode(m)
        for k, v in r.items():
            out[f"{m}_{k}"] = v[sl]
    return out


def run_cockpit(export_gif: bool = False, out_path: Path | None = None) -> None:
    if export_gif:
        matplotlib.use("Agg")

    params = {"kp": 0.28, "ki": 0.0018, "kd": 8.5, "t_sp": 40.0, "use_ml": True}
    data = simulate_24h(**params)

    fig = plt.figure(figsize=(15, 8.8), facecolor="#0f172a")
    fig.suptitle("Immersion Cooling Live Control Cockpit: Fixed vs Classical PID vs ML + PID",
                 color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)

    gs_top = 0.90
    gs_bot = 0.08 if export_gif else 0.20
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.97, top=gs_top, bottom=gs_bot, wspace=0.26, hspace=0.34)

    ax_tank = fig.add_subplot(gs[0, 0])
    ax_load = fig.add_subplot(gs[0, 1])
    ax_tb   = fig.add_subplot(gs[0, 2])
    ax_tj   = fig.add_subplot(gs[1, 0])
    ax_flow = fig.add_subplot(gs[1, 1])
    ax_pue  = fig.add_subplot(gs[1, 2])

    rng = np.random.default_rng(11)
    px = rng.uniform(0.15, 0.85, 36)
    py = rng.uniform(0.12, 0.88, 36)

    def style_ax(a, title, xlabel, ylabel):
        a.set_facecolor("#1e293b")
        a.set_title(title, color="#e2e8f0", fontsize=10, fontweight="bold")
        a.set_xlabel(xlabel, color="#94a3b8", fontsize=8.5)
        a.set_ylabel(ylabel, color="#94a3b8", fontsize=8.5)
        a.tick_params(colors="#94a3b8", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#475569")
        a.grid(True, color="#334155", alpha=0.5, lw=0.6)

    def update(frame: int):
        nonlocal px, py
        idx = frame % len(data["t_hr"])
        t_now = data["t_hr"][:idx + 1]
        hr = data["t_hr"][idx]

        # 1. Live Tank Thermal Cross-Section (ML+PID)
        ax_tank.clear()
        ax_tank.set_facecolor("#0b132b")
        ax_tank.set_xlim(0, 1)
        ax_tank.set_ylim(0, 1)
        ax_tank.axis("off")
        tb_val = data["ml_pid_Tb"][idx]
        tj_val = data["ml_pid_Tj"][idx]
        md_val = data["ml_pid_md"][idx]

        # Fluid thermal tint
        warmth = np.clip((tb_val - 34.0) / 14.0, 0.0, 1.0)
        bath_rgb = (0.12 + 0.72 * warmth, 0.55 - 0.25 * warmth, 0.88 - 0.65 * warmth)
        ax_tank.add_patch(Rectangle((0.08, 0.08), 0.84, 0.82, facecolor=bath_rgb, edgecolor="#cbd5e1", lw=2, alpha=0.45))

        # 5 server blades glowing with Tj
        die_warm = np.clip((tj_val - 48.0) / 30.0, 0.0, 1.0)
        die_rgb = (0.98, 0.85 - 0.68 * die_warm, 0.15)
        for bx in np.linspace(0.16, 0.76, 5):
            ax_tank.add_patch(Rectangle((bx, 0.24), 0.08, 0.50, facecolor="#1e293b", edgecolor="#94a3b8", lw=1))
            ax_tank.add_patch(Rectangle((bx + 0.015, 0.34), 0.05, 0.28, facecolor=die_rgb, edgecolor="none"))

        # Rising convective fluid particles (speed ~ pump flow)
        py = py + 0.025 + 0.035 * md_val
        wrap = py > 0.88
        py[wrap] = 0.12
        px[wrap] = rng.uniform(0.12, 0.88, int(np.sum(wrap)))
        ax_tank.scatter(px, py, s=16, c="#e0f2fe", alpha=0.75)

        ax_tank.set_title(f"Live Immersion Tank (t = {hr:04.1f} h)", color="#38bdf8", fontsize=10, fontweight="bold")
        ax_tank.text(0.50, 0.94, f"ML+PID | Tj={tj_val:.1f}C | Tb={tb_val:.1f}C | Flow={md_val:.2f} kg/s",
                     color="#f8fafc", fontsize=8.2, ha="center", fontweight="bold")

        # 2. IT Load & ML Forecast
        ax_load.clear()
        style_ax(ax_load, "AI/HPC Workload & ML 10-min Forecast", "Hour", "Power [kW]")
        ax_load.plot(t_now, data["Q_IT"][:idx + 1], color="#f8fafc", lw=2, label="Actual Q_IT")
        ax_load.plot(t_now, data["Q_pred"][:idx + 1], color="#38bdf8", lw=1.4, ls="--", label="ML Forecast")
        ax_load.set_xlim(0, 24); ax_load.set_ylim(10, 68)
        ax_load.legend(loc="upper left", fontsize=7.5, facecolor="#0f172a", labelcolor="white")

        # 3. Dielectric Bath Temp Tb
        ax_tb.clear()
        style_ax(ax_tb, "Bulk Dielectric Bath Temperature (Tb)", "Hour", "Temp [C]")
        ax_tb.plot(t_now, data["fixed_Tb"][:idx + 1], color="#94a3b8", lw=1.5, label="Fixed")
        ax_tb.plot(t_now, data["pid_Tb"][:idx + 1], color="#60a5fa", lw=1.8, label="PID")
        ax_tb.plot(t_now, data["ml_pid_Tb"][:idx + 1], color="#f43f5e", lw=2.2, label="ML+PID")
        ax_tb.axhline(data["T_sp"], color="#34d399", ls="--", lw=1.2, label=f"SP ({data['T_sp']:.0f}C)")
        ax_tb.set_xlim(0, 24); ax_tb.set_ylim(31, 50)
        ax_tb.legend(loc="upper left", fontsize=7.2, facecolor="#0f172a", labelcolor="white")

        # 4. Silicon Junction Temp Tj
        ax_tj.clear()
        style_ax(ax_tj, "CPU/GPU Silicon Junction Temp (Tj)", "Hour", "Temp [C]")
        ax_tj.plot(t_now, data["fixed_Tj"][:idx + 1], color="#94a3b8", lw=1.5, label="Fixed")
        ax_tj.plot(t_now, data["pid_Tj"][:idx + 1], color="#60a5fa", lw=1.8, label="PID")
        ax_tj.plot(t_now, data["ml_pid_Tj"][:idx + 1], color="#f43f5e", lw=2.2, label="ML+PID")
        ax_tj.axhline(75.0, color="#facc15", ls="--", lw=1.2, label="75C Warn")
        ax_tj.set_xlim(0, 24); ax_tj.set_ylim(42, 82)
        ax_tj.legend(loc="upper left", fontsize=7.2, facecolor="#0f172a", labelcolor="white")

        # 5. CDU Pump Flow Rate & ML Feedforward
        ax_flow.clear()
        style_ax(ax_flow, "CDU Pump Flow Rate & ML Feedforward", "Hour", "Flow [kg/s]")
        ax_flow.plot(t_now, data["fixed_md"][:idx + 1], color="#94a3b8", lw=1.4, label="Fixed")
        ax_flow.plot(t_now, data["pid_md"][:idx + 1], color="#60a5fa", lw=1.7, label="PID")
        ax_flow.plot(t_now, data["ml_pid_md"][:idx + 1], color="#f43f5e", lw=2.1, label="ML+PID")
        ax_flow.plot(t_now, data["ml_pid_mff"][:idx + 1], color="#34d399", lw=1.3, ls=":", label="ML FF")
        ax_flow.set_xlim(0, 24); ax_flow.set_ylim(0.1, 2.65)
        ax_flow.legend(loc="upper left", fontsize=7.2, facecolor="#0f172a", labelcolor="white")

        # 6. Cumulative Cooling Energy & Live PUE
        ax_pue.clear()
        style_ax(ax_pue, "Cumulative Cooling Energy [kWh]", "Hour", "Energy [kWh]")
        ax_pue.plot(t_now, data["fixed_kwh"][:idx + 1], color="#94a3b8", lw=1.8, label=f"Fixed ({data['fixed_kwh'][idx]:.1f} kWh)")
        ax_pue.plot(t_now, data["pid_kwh"][:idx + 1], color="#60a5fa", lw=1.8, label=f"PID ({data['pid_kwh'][idx]:.1f} kWh)")
        ax_pue.plot(t_now, data["ml_pid_kwh"][:idx + 1], color="#f43f5e", lw=2.2, label=f"ML+PID ({data['ml_pid_kwh'][idx]:.1f} kWh)")
        ax_pue.set_xlim(0, 24); ax_pue.set_ylim(0, max(data["fixed_kwh"][-1] * 1.12, 10))
        ax_pue.legend(loc="upper left", fontsize=7.4, facecolor="#0f172a", labelcolor="white")
        ax_pue.text(12.0, data["fixed_kwh"][-1] * 0.12,
                    f"Live PUE (ML+PID): {data['ml_pid_pue'][idx]:.4f}",
                    color="#4ade80", fontsize=8.8, ha="center", fontweight="bold")

    # Interactive Sliders & ML Toggle (GUI mode)
    if not export_gif:
        ax_kp = fig.add_axes([0.08, 0.11, 0.22, 0.025], facecolor="#1e293b")
        ax_ki = fig.add_axes([0.08, 0.06, 0.22, 0.025], facecolor="#1e293b")
        ax_kd = fig.add_axes([0.38, 0.11, 0.22, 0.025], facecolor="#1e293b")
        ax_sp = fig.add_axes([0.38, 0.06, 0.22, 0.025], facecolor="#1e293b")
        ax_ck = fig.add_axes([0.70, 0.06, 0.20, 0.08], facecolor="#1e293b")

        s_kp = Slider(ax_kp, "Kp", 0.05, 0.80, valinit=params["kp"], color="#38bdf8")
        s_ki = Slider(ax_ki, "Ki", 0.0002, 0.006, valinit=params["ki"], color="#38bdf8")
        s_kd = Slider(ax_kd, "Kd", 0.0, 20.0, valinit=params["kd"], color="#38bdf8")
        s_sp = Slider(ax_sp, "Tb SP (C)", 34.0, 46.0, valinit=params["t_sp"], color="#34d399")
        chk  = CheckButtons(ax_ck, ["ML Feedforward ON"], [True])

        for s in (s_kp, s_ki, s_kd, s_sp):
            s.label.set_color("white")
            s.valtext.set_color("white")
        for lbl in chk.labels:
            lbl.set_color("white")

        def recompute(_val=None):
            nonlocal data
            params["kp"] = s_kp.val
            params["ki"] = s_ki.val
            params["kd"] = s_kd.val
            params["t_sp"] = s_sp.val
            data = simulate_24h(**params)

        def on_chk(_label):
            params["use_ml"] = not params["use_ml"]
            recompute()

        s_kp.on_changed(recompute)
        s_ki.on_changed(recompute)
        s_kd.on_changed(recompute)
        s_sp.on_changed(recompute)
        chk.on_clicked(on_chk)

    n_frames = len(data["t_hr"])
    anim = FuncAnimation(fig, update, frames=n_frames, interval=75, blit=False)

    if export_gif:
        target = out_path or (Path(__file__).resolve().parent / "outputs" / "ml_pid_control_animation.gif")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Rendering ML+PID control animation ({n_frames} frames) to {target} ...")
        anim.save(str(target), writer=PillowWriter(fps=14))
        plt.close(fig)
        print("Saved:", target)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive ML + PID Immersion Cooling Control Animation")
    parser.add_argument("--export-gif", action="store_true", help="Export headless animated GIF instead of GUI")
    args = parser.parse_args()
    run_cockpit(export_gif=args.export_gif)
