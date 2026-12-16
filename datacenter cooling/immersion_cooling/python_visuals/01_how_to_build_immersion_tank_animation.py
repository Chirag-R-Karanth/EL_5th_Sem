#!/usr/bin/env python3
"""
01_how_to_build_immersion_tank_animation.py
===========================================
Interactive & Exportable Animated Visual Guide:
"How to Build & Operate an ML + PID Data Center Immersion Cooling System"

Features:
  - 6-Stage animated physical assembly blueprint (Tank -> Dielectric Fluid ->
    Submerged Server Blades -> CDU Pump & Plate Heat Exchanger -> Sensor &
    Safety Interlock Network -> Live ML + PID Closed-Loop Convection).
  - Live animated dielectric fluid particles rising via buoyancy/forced flow,
    changing color from cool blue (inlet) to warm red-orange (server exhaust),
    and cooling across the Plate Heat Exchanger.
  - Interactive mode (default): Matplotlib sliders & buttons for Stage,
    IT Load (kW), and Fluid Type (EC-100 / Mineral Oil / Novec 7100).
  - Headless export mode (`--export-gif`): Saves `outputs/immersion_build_and_flow.gif`.

Usage:
  python 01_how_to_build_immersion_tank_animation.py              # Interactive GUI
  python 01_how_to_build_immersion_tank_animation.py --export-gif # Export GIF
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Slider, RadioButtons, Button


FLUIDS = {
    "EC-100": {"cp": 2150.0, "color_cold": "#38bdf8", "color_hot": "#f97316", "h0": 650.0, "boil": False},
    "Mineral Oil": {"cp": 1950.0, "color_cold": "#a78bfa", "color_hot": "#ef4444", "h0": 480.0, "boil": False},
    "Novec 7100": {"cp": 1183.0, "color_cold": "#34d399", "color_hot": "#facc15", "h0": 2800.0, "boil": True},
}

STAGE_INFO = [
    ("STAGE 1/6: Insulated Tank Chassis & Spill Containment",
     "Fabricate 304 stainless-steel tank (1.40m x 0.70m x 0.85m) with 35mm polyurethane\n"
     "insulation, EPDM chemical seals, overflow weir, and secondary leak-detection tray."),
    ("STAGE 2/6: Bottom Distribution Manifold & Dielectric Fluid Fill",
     "Install perforated bottom diffuser manifold for laminar upward flow.\n"
     "Fill with 650 L non-conductive dielectric coolant (EC-100: >1,400x heat capacity of air)."),
    ("STAGE 3/6: Vertical Submerged AI/GPU Server Blades",
     "Remove server fans (saves ~12% server power), replace thermal paste with Indium/PTM,\n"
     "and lower 10x high-density blades (40-60 kW) vertically into the dielectric bath."),
    ("STAGE 4/6: External CDU — Variable-Speed Pump & Plate Heat Exchanger",
     "Connect hot overflow weir -> VFD centrifugal pump -> brazed plate heat exchanger (CDU)\n"
     "-> facility dry cooler / cooling tower -> chilled dielectric return to bottom manifold."),
    ("STAGE 5/6: Telemetry Sensors & Hard Safety Interlocks",
     "Mount RTD/thermocouple sensors (Tj, Tb, Thx, Tamb), Coriolis flowmeter, level switch,\n"
     "and deterministic safety PLC relay (forces max flow if Tj >= 82 C or Tb >= 52 C)."),
    ("STAGE 6/6: Live ML Predictive Layer + Anti-Windup PID Control Loop",
     "ML neural layer forecasts IT load 10 min ahead -> feeds forward pump flow m_ff;\n"
     "PID trims residual error to hold bath at 40 C with PUE ~1.04 and zero hot spots!"),
]


def lerp_color(hex1: str, hex2: str, t: float) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0))
    c1 = np.array([int(hex1[i:i+2], 16) for i in (1, 3, 5)]) / 255.0
    c2 = np.array([int(hex2[i:i+2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(c1 * (1 - t) + c2 * t)


def build_animation(export_gif: bool = False, out_path: Path | None = None) -> None:
    if export_gif:
        matplotlib.use("Agg")

    fig = plt.figure(figsize=(14, 8.2), facecolor="#0f172a")
    if export_gif:
        ax = fig.add_axes([0.03, 0.06, 0.94, 0.84])
    else:
        ax = fig.add_axes([0.03, 0.16, 0.78, 0.76])

    state = {
        "stage": 1,
        "load_kw": 45.0,
        "fluid": "EC-100",
        "paused": False,
        "auto_cycle": export_gif,
    }

    # Initialize 65 fluid tracer particles inside tank + external CDU loop
    rng = np.random.default_rng(7)
    n_tank_p = 55
    px = rng.uniform(1.15, 5.85, n_tank_p)
    py = rng.uniform(1.25, 4.75, n_tank_p)

    # Loop particles traveling around CDU pipe (weir -> pump -> HX -> return)
    n_loop_p = 18
    loop_s = np.linspace(0, 1, n_loop_p, endpoint=False)

    def loop_xy(s: float) -> tuple[float, float]:
        # Path segments: weir(6.0,4.5)->(7.8,4.5)->pump(7.8,3.2)->HX(9.6,3.2)->(9.6,1.1)->return(1.2,1.1)
        pts = np.array([
            [5.95, 4.55], [7.80, 4.55], [7.80, 3.20],
            [9.65, 3.20], [9.65, 1.05], [1.15, 1.05], [1.15, 1.35]
        ])
        segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(segs)])
        dist = (s % 1.0) * cum[-1]
        idx = int(np.searchsorted(cum, dist, side="right")) - 1
        idx = min(max(idx, 0), len(segs) - 1)
        frac = (dist - cum[idx]) / (segs[idx] + 1e-9)
        xy = pts[idx] * (1 - frac) + pts[idx + 1] * frac
        return float(xy[0]), float(xy[1])

    def draw_scene(frame: int):
        nonlocal px, py, loop_s
        if state["auto_cycle"]:
            # Cycle smoothly through all 6 build stages in the exported GIF
            if frame < 18:
                state["stage"] = 1
            elif frame < 36:
                state["stage"] = 2
            elif frame < 54:
                state["stage"] = 3
            elif frame < 72:
                state["stage"] = 4
            elif frame < 90:
                state["stage"] = 5
            else:
                state["stage"] = 6
                state["load_kw"] = 40.0 + 18.0 * np.sin((frame - 90) * 0.14)

        ax.clear()
        ax.set_facecolor("#0f172a")
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 6.8)
        ax.axis("off")

        stg = state["stage"]
        q_kw = state["load_kw"]
        f_cfg = FLUIDS[state["fluid"]]

        # Compute live physics readouts for display
        m_dot = np.clip((q_kw * 1000.0) / (f_cfg["cp"] * 12.0), 0.25, 2.50)
        h_conv = f_cfg["h0"] * (m_dot ** 0.8)
        R_tot = 0.00025 + 1.0 / (h_conv * 12.0)
        T_b = 39.4 + 0.04 * (q_kw - 40.0) if stg >= 6 else 42.5 + 0.12 * (q_kw - 40.0)
        T_j = T_b + q_kw * 1000.0 * R_tot
        P_cool_kw = (450.0 * (m_dot ** 3) + 0.018 * q_kw * 1000.0 + 350.0) / 1000.0
        pue = 1.0 + P_cool_kw / max(q_kw, 1.0)

        # Header Banner
        title_txt, desc_txt = STAGE_INFO[stg - 1]
        ax.text(0.2, 6.45, title_txt, color="#38bdf8", fontsize=14, fontweight="bold", va="top")
        ax.text(0.2, 6.08, desc_txt, color="#cbd5e1", fontsize=9.8, va="top")

        # Progress bar dots (top right)
        for s_i in range(1, 7):
            c_dot = "#38bdf8" if s_i <= stg else "#334155"
            ax.add_patch(Circle((9.4 + (s_i - 1) * 0.45, 6.32), 0.13, color=c_dot, zorder=5))
            ax.text(9.4 + (s_i - 1) * 0.45, 6.32, str(s_i), color="#0f172a" if s_i <= stg else "#94a3b8",
                    ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)

        # ---------------- STAGE 1: Insulated Stainless Tank + Leak Tray ----------------
        # Leak containment tray
        ax.add_patch(Rectangle((0.65, 0.55), 5.80, 0.30, facecolor="#1e293b", edgecolor="#64748b", lw=1.8))
        ax.text(3.55, 0.70, "SECONDARY LEAK CONTAINMENT TRAY + OPTICAL LEAK SENSOR",
                color="#94a3b8", fontsize=7.5, ha="center", va="center", fontweight="bold")

        # Polyurethane thermal insulation jacket
        ax.add_patch(FancyBboxPatch((0.85, 0.90), 5.40, 4.35, boxstyle="round,pad=0.05",
                                    facecolor="#334155", edgecolor="#94a3b8", lw=2.2))
        # Inner 304 stainless steel tank cavity
        ax.add_patch(Rectangle((1.05, 1.15), 5.00, 3.90, facecolor="#0b132b", edgecolor="#cbd5e1", lw=1.8))
        # Hinged sealed lid (drawn open in stages 1-3, closed in 4-6)
        if stg <= 3:
            ax.plot([0.90, 2.20], [5.28, 5.72], color="#94a3b8", lw=4)
            ax.text(2.35, 5.65, "Hinged Gas-Tight Lid (Open for Assembly)", color="#94a3b8", fontsize=8)
        else:
            ax.add_patch(Rectangle((0.90, 5.20), 5.30, 0.14, facecolor="#475569", edgecolor="#cbd5e1", lw=1.5))
            ax.text(3.55, 5.42, "Sealed Lid + Vapor Condenser Coil (Two-Phase Ready)",
                    color="#94a3b8", fontsize=8, ha="center")

        ax.text(3.55, 1.02, "304 Stainless Tank + 35mm Insulation (1.40m x 0.70m x 0.85m)",
                color="#e2e8f0", fontsize=7.5, ha="center", va="center")

        # ---------------- STAGE 2: Dielectric Fluid & Bottom Manifold ----------------
        if stg >= 2:
            # Fluid thermal gradient background (bottom cool -> top warm)
            n_bands = 24
            for b in range(n_bands):
                frac = b / (n_bands - 1)
                y0 = 1.18 + frac * 3.65
                col = lerp_color(f_cfg["color_cold"], f_cfg["color_hot"], frac * (0.35 if stg < 3 else 0.78))
                ax.add_patch(Rectangle((1.07, y0), 4.96, 3.65 / n_bands + 0.01,
                                       facecolor=col, edgecolor="none", alpha=0.28))

            # Bottom perforated diffuser manifold
            ax.add_patch(Rectangle((1.15, 1.22), 4.80, 0.22, facecolor="#0284c7", edgecolor="#7dd3fc", lw=1.4))
            for hole_x in np.linspace(1.35, 5.75, 16):
                ax.add_patch(Circle((hole_x, 1.33), 0.04, color="#e0f2fe"))
            ax.text(3.55, 1.54, f"Dielectric Coolant: {state['fluid']} (650 L) — Bottom Laminar Diffuser",
                    color="#e0f2fe", fontsize=8, ha="center", fontweight="bold")

            # Overflow Weir at top-right of tank
            ax.add_patch(Rectangle((5.72, 4.35), 0.32, 0.50, facecolor="#1e293b", edgecolor="#fb923c", lw=1.5))
            ax.text(5.88, 4.96, "Weir", color="#fdba74", fontsize=7.5, ha="center")

        # ---------------- STAGE 3: Submerged Vertical Server Blades ----------------
        if stg >= 3:
            blade_xs = np.linspace(1.35, 5.25, 8)
            heat_ratio = np.clip((q_kw - 15.0) / 45.0, 0.1, 1.0)
            die_col = lerp_color("#fbbf24", "#ef4444", heat_ratio)
            for idx_b, bx in enumerate(blade_xs):
                # Blade PCB chassis
                ax.add_patch(Rectangle((bx, 1.85), 0.34, 2.45, facecolor="#1e293b",
                                       edgecolor="#94a3b8", lw=1.2, zorder=3))
                # Dual GPU/CPU silicon dies + passive finned heatsinks
                ax.add_patch(Rectangle((bx + 0.06, 2.25), 0.22, 0.55, facecolor=die_col,
                                       edgecolor="#fef08a", lw=0.9, zorder=4))
                ax.add_patch(Rectangle((bx + 0.06, 3.20), 0.22, 0.55, facecolor=die_col,
                                       edgecolor="#fef08a", lw=0.9, zorder=4))
            ax.text(3.45, 4.42, f"8x Submerged AI/GPU Server Blades ({q_kw:.1f} kW IT Load, Fans Removed)",
                    color="#fef08a", fontsize=8.3, ha="center", fontweight="bold", zorder=5)

        # ---------------- STAGE 4: External CDU (Pump + Plate HX + Dry Cooler) ----------------
        if stg >= 4:
            # Hot return pipe (tank weir -> pump -> HX)
            ax.plot([6.04, 7.80, 7.80], [4.55, 4.55, 3.20], color="#f97316", lw=4.5, zorder=2)
            ax.plot([7.80, 9.65], [3.20, 3.20], color="#fb923c", lw=4.5, zorder=2)
            # Cold supply pipe (HX -> bottom manifold)
            ax.plot([9.65, 9.65, 1.15, 1.15], [2.40, 1.05, 1.05, 1.33], color="#38bdf8", lw=4.5, zorder=2)

            # VFD Circulation Pump
            ax.add_patch(Circle((7.80, 3.20), 0.42, facecolor="#1e293b", edgecolor="#38bdf8", lw=2.2, zorder=4))
            # Rotating impeller blades
            ang = (frame * (0.25 + 0.25 * m_dot)) if not state["paused"] else 0.0
            for k_imp in range(4):
                a = ang + k_imp * np.pi / 2
                ax.plot([7.80, 7.80 + 0.30 * np.cos(a)], [3.20, 3.20 + 0.30 * np.sin(a)],
                        color="#7dd3fc", lw=2.2, zorder=5)
            ax.text(7.80, 2.55, f"VFD CDU Pump\n{m_dot:.2f} kg/s", color="#7dd3fc",
                    fontsize=8, ha="center", va="top", fontweight="bold")

            # Brazed Plate Heat Exchanger (CDU)
            ax.add_patch(FancyBboxPatch((9.15, 2.35), 1.00, 1.40, boxstyle="round,pad=0.04",
                                        facecolor="#1e293b", edgecolor="#a78bfa", lw=2.2, zorder=4))
            for py_hx in np.linspace(2.50, 3.60, 7):
                ax.plot([9.25, 10.05], [py_hx, py_hx], color="#c4b5fd", lw=1.1, zorder=5)
            ax.text(9.65, 3.92, "Plate Heat\nExchanger (CDU)", color="#ddd6fe",
                    fontsize=8, ha="center", va="bottom", fontweight="bold")

            # Secondary Facility Dry Cooler / Cooling Tower
            ax.add_patch(FancyBboxPatch((10.65, 2.35), 1.30, 1.40, boxstyle="round,pad=0.05",
                                        facecolor="#0f2942", edgecolor="#22d3ee", lw=2.0, zorder=4))
            ax.plot([10.15, 10.65], [3.40, 3.40], color="#f87171", lw=3)
            ax.plot([10.15, 10.65], [2.70, 2.70], color="#38bdf8", lw=3)
            ax.text(11.30, 3.05, "Facility\nDry Cooler\n(Chilled\nWater)", color="#67e8f9",
                    fontsize=8, ha="center", va="center", fontweight="bold")

        # ---------------- STAGE 5: Sensors & Safety Interlock ----------------
        if stg >= 5:
            # Sensor markers on tank
            sensors = [(3.4, 3.45, "Tj"), (5.35, 4.60, "Tb"), (6.80, 1.05, "Thx"), (7.0, 4.55, "Flow")]
            for sx, sy, slbl in sensors:
                ax.add_patch(Circle((sx, sy), 0.14, facecolor="#facc15", edgecolor="#0f172a", lw=1.2, zorder=7))
                ax.text(sx, sy + 0.24, slbl, color="#fde047", fontsize=7.5, ha="center", fontweight="bold", zorder=8)

            # Safety Interlock PLC Box
            ax.add_patch(FancyBboxPatch((6.60, 4.95), 2.15, 0.85, boxstyle="round,pad=0.05",
                                        facecolor="#450a0a", edgecolor="#ef4444", lw=1.8, zorder=5))
            ax.text(7.67, 5.38, "HARD SAFETY INTERLOCK\nTrip: Tj>=82C | Tb>=52C",
                    color="#fca5a5", fontsize=7.5, ha="center", va="center", fontweight="bold", zorder=6)

        # ---------------- STAGE 6: ML Layer + PID Closed-Loop Controller ----------------
        if stg >= 6:
            # ML Predictive Layer box
            ax.add_patch(FancyBboxPatch((9.10, 4.95), 2.85, 0.85, boxstyle="round,pad=0.05",
                                        facecolor="#172554", edgecolor="#38bdf8", lw=2.0, zorder=5))
            ax.text(10.52, 5.38, "ML PREDICTIVE LAYER + PID\n10-min Forecast -> Feedforward m_ff\n+ Anti-Windup Gain-Scheduled PID",
                    color="#bae6fd", fontsize=7.4, ha="center", va="center", fontweight="bold", zorder=6)

            # Control signal dashed arrow from ML+PID to VFD Pump
            ax.annotate("", xy=(7.80, 3.65), xytext=(9.30, 4.95),
                        arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.0, ls="--"), zorder=6)

            # Live Telemetry Readout Card
            card = FancyBboxPatch((10.25, 0.55), 1.75, 1.55, boxstyle="round,pad=0.05",
                                  facecolor="#1e293b", edgecolor="#34d399", lw=1.8, zorder=5)
            ax.add_patch(card)
            ax.text(11.12, 1.92, "LIVE TELEMETRY", color="#34d399", fontsize=8, ha="center", fontweight="bold", zorder=6)
            ax.text(11.12, 1.62, f"Tj (Die): {T_j:.1f} C", color="#fca5a5", fontsize=8, ha="center", zorder=6)
            ax.text(11.12, 1.36, f"Tb (Bath): {T_b:.1f} C", color="#93c5fd", fontsize=8, ha="center", zorder=6)
            ax.text(11.12, 1.10, f"Flow: {m_dot:.2f} kg/s", color="#fde047", fontsize=8, ha="center", zorder=6)
            ax.text(11.12, 0.82, f"PUE: {pue:.4f}", color="#4ade80", fontsize=9, ha="center", fontweight="bold", zorder=6)

        # ---------------- Animate Fluid Particles (Stages 2-6) ----------------
        if stg >= 2:
            speed = (0.045 + 0.055 * m_dot) if (stg >= 4 and not state["paused"]) else (0.025 if not state["paused"] else 0.0)
            py = py + speed
            wrap = py > 4.82
            py[wrap] = 1.28 + rng.uniform(0, 0.25, int(np.sum(wrap)))
            px[wrap] = rng.uniform(1.15, 5.85, int(np.sum(wrap)))

            for i_p in range(n_tank_p):
                frac_y = (py[i_p] - 1.25) / 3.55
                p_col = lerp_color(f_cfg["color_cold"], f_cfg["color_hot"], frac_y if stg >= 3 else 0.1)
                rad = 0.055 if (f_cfg["boil"] and stg >= 3 and frac_y > 0.55) else 0.042
                ax.add_patch(Circle((px[i_p], py[i_p]), rad, color=p_col, alpha=0.85, zorder=4))

        if stg >= 4:
            if not state["paused"]:
                loop_s = (loop_s + 0.015 * (0.6 + 0.6 * m_dot)) % 1.0
            for s_val in loop_s:
                lx, ly = loop_xy(s_val)
                p_col = f_cfg["color_hot"] if s_val < 0.45 else f_cfg["color_cold"]
                ax.add_patch(Circle((lx, ly), 0.065, color=p_col, edgecolor="white", lw=0.4, zorder=6))

    # Add interactive controls when running in GUI mode
    if not export_gif:
        ax_stg = fig.add_axes([0.08, 0.08, 0.40, 0.03], facecolor="#1e293b")
        sl_stg = Slider(ax_stg, "Build Stage", 1, 6, valinit=1, valstep=1, color="#38bdf8")
        sl_stg.label.set_color("white")
        sl_stg.valtext.set_color("white")

        ax_ld = fig.add_axes([0.08, 0.03, 0.40, 0.03], facecolor="#1e293b")
        sl_ld = Slider(ax_ld, "IT Load (kW)", 15, 65, valinit=45, valstep=1, color="#f97316")
        sl_ld.label.set_color("white")
        sl_ld.valtext.set_color("white")

        ax_rad = fig.add_axes([0.83, 0.55, 0.14, 0.22], facecolor="#1e293b")
        rad = RadioButtons(ax_rad, list(FLUIDS.keys()), active=0)
        for lbl in rad.labels:
            lbl.set_color("white")
            lbl.set_fontsize(9)

        ax_btn = fig.add_axes([0.83, 0.42, 0.14, 0.06])
        btn = Button(ax_btn, "Play / Pause", color="#334155", hovercolor="#475569")
        btn.label.set_color("white")

        def on_stg(val):
            state["stage"] = int(val)
        def on_ld(val):
            state["load_kw"] = float(val)
        def on_rad(label):
            state["fluid"] = str(label)
        def on_btn(_event):
            state["paused"] = not state["paused"]

        sl_stg.on_changed(on_stg)
        sl_ld.on_changed(on_ld)
        rad.on_clicked(on_rad)
        btn.on_clicked(on_btn)

    n_frames = 126 if export_gif else 400
    anim = FuncAnimation(fig, draw_scene, frames=n_frames, interval=85, blit=False)

    if export_gif:
        target = out_path or (Path(__file__).resolve().parent / "outputs" / "immersion_build_and_flow.gif")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Rendering animated GIF ({n_frames} frames) to {target} ...")
        anim.save(str(target), writer=PillowWriter(fps=12))
        plt.close(fig)
        print("Saved:", target)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive Immersion Cooling Build & Flow Animation")
    parser.add_argument("--export-gif", action="store_true", help="Export headless animated GIF instead of GUI")
    args = parser.parse_args()
    build_animation(export_gif=args.export_gif)
