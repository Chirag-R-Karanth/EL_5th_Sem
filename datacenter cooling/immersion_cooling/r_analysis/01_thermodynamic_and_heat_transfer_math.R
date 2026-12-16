#!/usr/bin/env Rscript
# ==============================================================================
# 01_thermodynamic_and_heat_transfer_math.R
# Mathematical & Thermodynamic Analysis of Data Center Immersion Cooling in R
#
# Covers:
#   1. Dielectric fluid thermophysical & dimensionless number analysis (Re, Pr, Nu, Bi)
#   2. Thermal resistance network & epsilon-NTU heat exchanger effectiveness
#   3. Two-phase nucleate boiling (Rohsenow) & Zuber Critical Heat Flux (CHF)
#   4. Comparison with repository's measured air-cooled rack exhaust data
#
# Works with Base R (no external packages required). Outputs high-res PNGs to
# ./figures/ and summary CSVs to ./tables/.
# ==============================================================================

fig_dir <- "figures"
tab_dir <- "tables"
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(tab_dir, showWarnings = FALSE, recursive = TRUE)

cat("=== 1. Dielectric Fluid Thermophysical & Dimensionless Analysis ===\n")

fluids <- data.frame(
  fluid     = c("EC-100 Hydrocarbon", "Mineral Oil", "Novec 7100 (2-Phase)", "Air (Baseline Ref)"),
  rho       = c(810,     850,     1510,    1.18),     # Density [kg/m^3]
  cp        = c(2150,    1950,    1183,    1005),     # Specific heat [J/(kg*K)]
  k_f       = c(0.138,   0.130,   0.069,   0.0262),   # Thermal conductivity [W/(m*K)]
  mu        = c(0.0085,  0.0160,  0.00058, 1.85e-5),  # Dynamic viscosity [Pa*s]
  h0        = c(650,     480,     2800,    45),       # Reference HTC [W/(m^2*K)]
  T_boil    = c(260,     280,     61,      NA),       # Boiling point [degC]
  stringsAsFactors = FALSE
)

# Volumetric heat capacity rho * cp [kJ/(m^3*K)] and Prandtl number Pr = cp * mu / k
fluids$vol_heat_cap_kj_m3K <- (fluids$rho * fluids$cp) / 1000
fluids$Pr                  <- (fluids$cp * fluids$mu) / fluids$k_f
# Heat capacity ratio relative to air
fluids$cap_ratio_vs_air    <- fluids$vol_heat_cap_kj_m3K / fluids$vol_heat_cap_kj_m3K[4]
# Characteristic channel geometry (server blade gap D_h = 0.018 m, cross-section A_ch = 0.08 m^2)
D_h  <- 0.018
A_ch <- 0.08
m_nom <- 1.2 # kg/s

fluids$velocity_m_s <- m_nom / (fluids$rho * A_ch)
fluids$Re_at_1_2kgs <- (fluids$rho * fluids$velocity_m_s * D_h) / fluids$mu
# Dittus-Boelter / Gnielinski Nusselt estimate
fluids$Nu_est <- ifelse(
  fluids$Re_at_1_2kgs > 2300,
  0.023 * (fluids$Re_at_1_2kgs^0.8) * (fluids$Pr^0.4),
  3.66 + (0.0668 * (D_h / 0.6) * fluids$Re_at_1_2kgs * fluids$Pr) /
    (1 + 0.04 * ((D_h / 0.6) * fluids$Re_at_1_2kgs * fluids$Pr)^(2/3))
)
# Biot number for 3 mm copper heat spreader (k_cu = 390 W/mK)
L_c_cu <- 0.003
k_cu   <- 390.0
fluids$Bi_spreader <- (fluids$h0 * L_c_cu) / k_cu

print(fluids[, c("fluid", "vol_heat_cap_kj_m3K", "cap_ratio_vs_air", "Pr", "Re_at_1_2kgs", "Nu_est", "Bi_spreader")])
write.csv(fluids, file.path(tab_dir, "dielectric_fluid_properties.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Figure R1: Volumetric Heat Capacity Ratio & Convective Thermal Resistance
# ------------------------------------------------------------------------------
png(file.path(fig_dir, "R1_fluid_thermodynamics.png"), width = 1400, height = 650, res = 140)
par(mfrow = c(1, 2), mar = c(5, 5, 4, 2))

# Panel A: Volumetric Heat Capacity (log scale)
cols <- c("#1f77b4", "#9467bd", "#2ca02c", "#d62728")
bp <- barplot(fluids$vol_heat_cap_kj_m3K,
              names.arg = c("EC-100", "Mineral\nOil", "Novec\n7100", "Air"),
              col = cols, log = "y", ylim = c(0.5, 5000),
              ylab = expression("Volumetric Heat Capacity " * rho * c[p] * " [kJ/(m"^3 * "K)]"),
              main = "Heat Carrying Capacity: Immersion vs Air")
grid(nx = NA, ny = NULL)
text(bp, fluids$vol_heat_cap_kj_m3K * 1.35,
     labels = paste0(round(fluids$vol_heat_cap_kj_m3K, 1), "\n(", round(fluids$cap_ratio_vs_air, 0), "x)"),
     cex = 0.85, font = 2)

# Panel B: Total Thermal Resistance R_tot(m_dot) vs Mass Flow Rate
m_grid <- seq(0.2, 2.5, length.out = 200)
A_surf <- 12.0
R_jc   <- 0.00025

R_ec100 <- (R_jc + 1 / (650  * (m_grid / 1.0)^0.8 * A_surf)) * 1000 # mK/W
R_oil   <- (R_jc + 1 / (480  * (m_grid / 1.0)^0.8 * A_surf)) * 1000
R_novec <- (R_jc + 1 / (2800 * (m_grid / 1.0)^0.8 * A_surf)) * 1000

plot(m_grid, R_oil, type = "l", col = cols[2], lwd = 2.5, ylim = c(0.2, 1.0),
     xlab = expression("Dielectric Mass Flow Rate " * dot(m) * " [kg/s]"),
     ylab = expression("Aggregate Thermal Resistance " * R[tot] * " [mK/W]"),
     main = expression("Thermal Resistance Network: " * R[tot] == R[jc] + 1 / (h(dot(m)) * A[s])))
lines(m_grid, R_ec100, col = cols[1], lwd = 2.5)
lines(m_grid, R_novec, col = cols[3], lwd = 2.5)
abline(h = R_jc * 1000, col = "gray40", lty = 2, lwd = 1.5)
grid()
legend("topright",
       legend = c("Mineral Oil", "EC-100 Hydrocarbon", "Novec 7100 (2-Phase)", "R_jc Floor (0.25 mK/W)"),
       col = c(cols[2], cols[1], cols[3], "gray40"),
       lwd = c(2.5, 2.5, 2.5, 1.5), lty = c(1, 1, 1, 2), bty = "n")
dev.off()

# ------------------------------------------------------------------------------
# 2. Plate Heat Exchanger (epsilon-NTU) & Two-Phase Boiling (Rohsenow + Zuber CHF)
# ------------------------------------------------------------------------------
cat("\n=== 2. Heat Exchanger (epsilon-NTU) & Two-Phase Boiling Analysis ===\n")

UA_hx <- 6500.0 # W/K
cp_ec <- 2150.0
NTU_grid <- UA_hx / (m_grid * cp_ec)
eps_counterflow <- 1 - exp(-NTU_grid) # C_min / C_max -> 0 approximation
Q_rej_kw <- eps_counterflow * m_grid * cp_ec * (40.0 - 24.0) / 1000.0 # at Tb=40C, Tcw=24C

# Rohsenow Nucleate Boiling Correlation for 3M Novec 7100 (T_sat = 61 C)
# q'' = mu_l * h_fg * sqrt(g*(rho_l - rho_v)/sigma) * (cp_l * dT_e / (C_sf * h_fg * Pr_l^n))^3
g_acc  <- 9.81
rho_l  <- 1510.0; rho_v <- 13.0
mu_l   <- 0.00058; h_fg <- 111600.0; cp_l <- 1183.0
sigma  <- 0.0136 # Surface tension [N/m]
Pr_l   <- cp_l * mu_l / 0.069
C_sf   <- 0.0065 # Enhanced micro-porous copper surface
n_exp  <- 1.7

# Zuber Critical Heat Flux (CHF) [W/cm^2]
q_chf_w_m2  <- 0.131 * h_fg * sqrt(rho_v) * (sigma * g_acc * (rho_l - rho_v))^0.25
q_chf_w_cm2 <- q_chf_w_m2 / 1e4
cat(sprintf("Novec 7100 Zuber Critical Heat Flux (CHF): %.2f W/cm^2 (%.1f kW/m^2)\n",
            q_chf_w_cm2, q_chf_w_m2 / 1000))

dT_excess <- seq(0.5, 18.0, length.out = 200)
q_boil_w_cm2 <- (mu_l * h_fg * sqrt(g_acc * (rho_l - rho_v) / sigma) *
                 ((cp_l * dT_excess) / (C_sf * h_fg * (Pr_l^n_exp)))^3) / 1e4
# Cap visual curve around CHF transition
q_boil_capped <- pmin(q_boil_w_cm2, q_chf_w_cm2 * 1.05)

png(file.path(fig_dir, "R2_hx_ntu_and_boiling.png"), width = 1400, height = 650, res = 140)
par(mfrow = c(1, 2), mar = c(5, 5, 4, 4))

# Panel A: CDU Plate Heat Exchanger Effectiveness & Heat Rejection
plot(m_grid, eps_counterflow * 100, type = "l", col = "#1f77b4", lwd = 2.5,
     xlab = expression("Dielectric Mass Flow Rate " * dot(m) * " [kg/s]"),
     ylab = "HX Effectiveness [%]", ylim = c(50, 100),
     main = expression("CDU Plate Heat Exchanger (" * epsilon * "-NTU Analysis)"))
grid()
par(new = TRUE)
plot(m_grid, Q_rej_kw, type = "l", col = "#d62728", lwd = 2.5, lty = 2,
     axes = FALSE, xlab = "", ylab = "", ylim = c(0, 75))
axis(side = 4, col.axis = "#d62728")
mtext("Max Heat Rejection at Tb=40C, Tcw=24C [kW]", side = 4, line = 2.5, col = "#d62728")
legend("bottomright", legend = c("Effectiveness (%)", "Heat Rejection (kW)"),
       col = c("#1f77b4", "#d62728"), lwd = 2.5, lty = c(1, 2), bty = "n")

# Panel B: Two-Phase Pool Boiling Curve (Rohsenow + Zuber CHF)
plot(dT_excess, q_boil_capped, type = "l", col = "#2ca02c", lwd = 2.8,
     xlab = expression("Wall Superheat " * Delta * T[e] == T[s] - T[sat] * " [K]"),
     ylab = expression("Surface Heat Flux q'' [W/cm"^2 * "]"),
     main = "Two-Phase Immersion Boiling Curve (Novec 7100)")
abline(h = q_chf_w_cm2, col = "#d62728", lty = 2, lwd = 2.0)
text(4.5, q_chf_w_cm2 * 0.94,
     sprintf("Zuber CHF Limit = %.1f W/cm^2", q_chf_w_cm2),
     col = "#d62728", font = 2)
grid()
dev.off()

# ------------------------------------------------------------------------------
# 3. Context Comparison Against Repository Air-Cooled Rack Data (Zenodo)
# ------------------------------------------------------------------------------
air_csv <- file.path("..", "..", "results", "tables", "rack_exhaust_comparison.csv")
if (file.exists(air_csv)) {
  cat("\n=== 3. Comparing Against Repository Air-Cooled Rack Exhaust Data ===\n")
  air_df <- read.csv(air_csv)
  # Equivalent immersion bath thermal uniformity across 12 rack U positions (20U-42U)
  # Immersion bath stratification is typically < 1.8 C top-to-bottom even at 40 kW (20x air load)
  imm_temp_c <- 38.8 + 0.08 * (air_df$rack_u - 20) # Minimal vertical gradient
  comp_df <- data.frame(
    rack_u              = air_df$rack_u,
    air_prev_2kw_c      = air_df$previous_c,
    air_retrofit_2kw_c  = air_df$retrofitted_c,
    immersion_40kw_tb_c = round(imm_temp_c, 2)
  )
  write.csv(comp_df, file.path(tab_dir, "air_vs_immersion_spatial_profile.csv"), row.names = FALSE)

  png(file.path(fig_dir, "R3_air_vs_immersion_uniformity.png"), width = 1200, height = 600, res = 140)
  par(mar = c(5, 5, 4, 2))
  plot(air_df$rack_u, air_df$retrofitted_c, type = "b", pch = 16, col = "#d62728", lwd = 2.2,
       ylim = c(20, 44),
       xlab = "Rack Height Position [U]",
       ylab = "Temperature [degC]",
       main = "Spatial Thermal Uniformity: Air-Cooled (2 kW Measured) vs Immersion Bath (40 kW Modeled)")
  lines(air_df$rack_u, air_df$previous_c, type = "b", pch = 17, col = "#ff7f0e", lwd = 2.0, lty = 2)
  lines(air_df$rack_u, imm_temp_c, type = "b", pch = 15, col = "#1f77b4", lwd = 2.5)
  grid()
  legend("topleft",
         legend = c("Air-Cooled Retrofitted Exhaust (2 kW, Zenodo Measured, Spread = 11.2 C)",
                    "Air-Cooled Previous Exhaust (2 kW, Zenodo Measured, Spread = 9.5 C)",
                    "Single-Phase Immersion Bath (40 kW Modeled, Spread = 1.8 C)"),
         col = c("#d62728", "#ff7f0e", "#1f77b4"),
         pch = c(16, 17, 15), lwd = c(2.2, 2.0, 2.5), lty = c(1, 2, 1), bty = "n", cex = 0.9)
  dev.off()
} else {
  cat("Note: Air-cooled CSV not found at", air_csv, "- skipping comparison plot.\n")
}

cat("Thermodynamic R analysis complete. Figures saved in ./figures/\n")
