#!/usr/bin/env Rscript
# ==============================================================================
# 02_control_theory_ml_pid_analysis.R
# Control Theory, Stability Analysis, and ML-Enhanced PID Simulation in R
#
# Covers:
#   1. Linearized 3-State Immersion Plant Jacobian (A, B, C) & Eigenvalue Poles
#   2. Frequency-Domain Stability: Bode Plot, Nyquist Contour, Gain/Phase Margins
#   3. Sensitivity S(jw) & Complementary Sensitivity T(jw) Robustness Analysis
#   4. Chronological ML Layer (Ridge + Nonlinear Basis) + 24h ODE Closed-Loop
#      Comparison: Fixed Flow vs Classical PID vs ML + PID
#   5. Statistical Performance Table (ITAE, IAE, ISE, Peak Tj/Tb, PUE, kWh)
# ==============================================================================

fig_dir <- "figures"
tab_dir <- "tables"
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(tab_dir, showWarnings = FALSE, recursive = TRUE)

set.seed(42)

# Unified EC-100 Plant Parameters
rho   <- 810.0;  cp    <- 2150.0; V_f   <- 0.65
C_j   <- 18000;  C_b   <- rho * V_f * cp; C_hx <- 85000
h0    <- 650.0;  A_s   <- 12.0;   R_jc  <- 0.00025
UA_hx <- 6500.0; UA_ls <- 12.0;   m0    <- 1.0
Q_nom <- 40000.0
T_b_sp <- 40.0;  T_j_lim <- 75.0

# PID Controller Gains
Kp <- 0.28; Ki <- 0.0018; Kd <- 8.5; N_filt <- 0.05; Kb_aw <- 0.05

# ==============================================================================
# 1. Linearized State-Space Model & Eigenvalues
# ==============================================================================
cat("=== 1. Linearized 3-State Immersion Plant & Eigenvalue Analysis ===\n")

m_eq    <- 1.2; T_amb_eq <- 28.0; T_cw_eq <- 24.0
h_eq    <- h0 * (m_eq / m0)^0.8
R_tot   <- R_jc + 1.0 / (h_eq * A_s)
eps_eq  <- 1.0 - exp(-UA_hx / (m_eq * cp))

T_b_eq  <- T_cw_eq + Q_nom / (eps_eq * m_eq * cp)
T_hx_eq <- T_b_eq - Q_nom / (m_eq * cp)
T_j_eq  <- T_b_eq + Q_nom * R_tot

A <- matrix(c(
  -1/(C_j*R_tot),   1/(C_j*R_tot),                                0,
   1/(C_b*R_tot),  -(1/(C_b*R_tot) + m_eq*cp/C_b + UA_ls/C_b),    m_eq*cp/C_b,
   0,               (1 - eps_eq)*m_eq*cp/C_hx,                   -m_eq*cp/C_hx
), nrow = 3, byrow = TRUE)

dR_dm   <- -(0.8 / m_eq) * (1.0 / (h_eq * A_s))
dQjb_dm <- -(T_j_eq - T_b_eq) / (R_tot^2) * dR_dm

B_u <- matrix(c(
  -dQjb_dm / C_j,
   (dQjb_dm - cp * (T_b_eq - T_hx_eq)) / C_b,
   (cp * (T_b_eq - T_hx_eq) - cp * eps_eq * (T_b_eq - T_cw_eq)) / C_hx
), ncol = 1)

C_out <- matrix(c(0, 1, 0), nrow = 1)

eigs <- eigen(A)$values
tau_sec <- -1 / Re(eigs)
cat(sprintf("Equilibrium @ 40 kW, 1.2 kg/s: Tj = %.2f C, Tb = %.2f C, Thx = %.2f C\n",
            T_j_eq, T_b_eq, T_hx_eq))
cat("Open-Loop Plant Poles (rad/s):", paste(round(Re(eigs), 6), collapse = ", "), "\n")
cat("Dominant Time Constants (s)  :", paste(round(tau_sec, 1), collapse = ", "), "\n")

# ==============================================================================
# 2. Frequency-Domain Analysis: Bode, Nyquist, Sensitivity S(jw) & T(jw)
# ==============================================================================
w <- 10^seq(-5, -1, length.out = 500)
G_jw <- complex(length(w))
L_jw <- complex(length(w))
S_jw <- complex(length(w))
T_jw <- complex(length(w))

I3 <- diag(3)
for (i in seq_along(w)) {
  s <- 1i * w[i]
  G_val <- -as.complex(C_out %*% solve(s * I3 - A, B_u))
  C_pid <- Kp + Ki / s + Kd * (s * N_filt / (s + N_filt))
  G_jw[i] <- G_val
  L_jw[i] <- C_pid * G_val
  S_jw[i] <- 1 / (1 + L_jw[i])
  T_jw[i] <- L_jw[i] / (1 + L_jw[i])
}

mag_dB <- 20 * log10(Mod(L_jw))
phase_deg <- Arg(L_jw) * 180 / pi
# Unwrap phase
for (i in 2:length(phase_deg)) {
  diff_p <- phase_deg[i] - phase_deg[i-1]
  if (diff_p > 180)  phase_deg[i:length(phase_deg)] <- phase_deg[i:length(phase_deg)] - 360
  if (diff_p < -180) phase_deg[i:length(phase_deg)] <- phase_deg[i:length(phase_deg)] + 360
}

# Gain Crossover & Phase Margin
gc_idx <- which.min(abs(mag_dB))
PM_deg <- 180 + phase_deg[gc_idx]
Ms_peak <- max(Mod(S_jw))
cat(sprintf("Phase Margin = %.1f deg at w_gc = %.5f rad/s | Peak Sensitivity M_s = %.3f\n",
            PM_deg, w[gc_idx], Ms_peak))

png(file.path(fig_dir, "R4_bode_nyquist_sensitivity.png"), width = 1400, height = 900, res = 140)
par(mfrow = c(2, 2), mar = c(5, 5, 4, 2))

plot(w, mag_dB, type = "l", log = "x", col = "#1f77b4", lwd = 2.2,
     xlab = expression("Frequency " * omega * " [rad/s]"),
     ylab = "Magnitude [dB]", main = "Open-Loop Bode Magnitude |L(jw)|")
abline(h = 0, col = "#d62728", lty = 2)
grid()

plot(w, phase_deg, type = "l", log = "x", col = "#1f77b4", lwd = 2.2,
     xlab = expression("Frequency " * omega * " [rad/s]"),
     ylab = "Phase [deg]", main = sprintf("Open-Loop Bode Phase (PM = %.1f deg)", PM_deg))
abline(h = -180, col = "#d62728", lty = 2)
grid()

plot(Re(L_jw), Im(L_jw), type = "l", col = "#1f77b4", lwd = 2.2,
     xlim = c(-2.2, 2.2), ylim = c(-2.2, 2.2), asp = 1,
     xlab = "Re(L(jw))", ylab = "Im(L(jw))", main = "Nyquist Stability Contour")
lines(Re(L_jw), -Im(L_jw), col = "#1f77b4", lty = 2)
points(-1, 0, pch = 4, col = "#d62728", cex = 1.8, lwd = 2.5)
th <- seq(0, 2*pi, length.out = 200)
lines(cos(th), sin(th), col = "gray50", lty = 3)
grid()

plot(w, 20*log10(Mod(S_jw)), type = "l", log = "x", col = "#d62728", lwd = 2.2,
     ylim = c(-40, 10),
     xlab = expression("Frequency " * omega * " [rad/s]"),
     ylab = "Magnitude [dB]",
     main = sprintf("Robustness: Sensitivity S & Comp. Sensitivity T (Ms=%.2f)", Ms_peak))
lines(w, 20*log10(Mod(T_jw)), col = "#2ca02c", lwd = 2.2)
abline(h = 0, col = "gray40", lty = 2)
grid()
legend("bottomleft", legend = c("|S(jw)| Disturbance Rejection", "|T(jw)| Noise Attenuation"),
       col = c("#d62728", "#2ca02c"), lwd = 2.2, bty = "n")
dev.off()

# ==============================================================================
# 3. ML Predictive Layer (Chronological Split) & 24h Closed-Loop Simulation
# ==============================================================================
cat("\n=== 2. Training ML Thermal Load Predictor (Chronological 70/15/15 Split) ===\n")

# 5-day training telemetry at 1-min resolution
N_tr_tot <- 5 * 24 * 60
t_tr_hr  <- (0:(N_tr_tot - 1)) / 60.0
diu_tr   <- 0.65 + 0.22*sin(2*pi*(t_tr_hr - 8)/24) + 0.08*sin(2*pi*(t_tr_hr - 15)/12)
b_cen    <- c(6.5, 14.0, 21.5, 31.0, 40.5, 55.0, 68.0, 82.5, 96.0, 108.5)
b_wid    <- c(1.2, 1.8,  1.0,  2.0,  1.5,  1.4,  2.2,  1.1,  1.6,  1.9)
b_amp    <- c(0.35, 0.45, 0.30, 0.50, 0.40, 0.42, 0.48, 0.35, 0.44, 0.52)
burst_tr <- rep(0, N_tr_tot)
for (k in seq_along(b_cen)) burst_tr <- burst_tr + b_amp[k]*exp(-0.5*((t_tr_hr - b_cen[k])/b_wid[k])^2)

noise_tr <- rnorm(N_tr_tot, 0, 0.025)
for (i in 2:N_tr_tot) noise_tr[i] <- 0.85*noise_tr[i-1] + 0.15*noise_tr[i]

Q_tr_kw  <- (Q_nom / 1000) * pmin(pmax(diu_tr + burst_tr + noise_tr, 0.25), 1.60)
Tamb_tr  <- 28.0 + 6.5*sin(2*pi*(t_tr_hr - 9)/24) + rnorm(N_tr_tot, 0, 0.3)

horizon <- 10
idx <- 6:(N_tr_tot - horizon)
df_ml <- data.frame(
  Q_now    = Q_tr_kw[idx],
  dQ_dt    = (Q_tr_kw[idx] - Q_tr_kw[idx - 5]) / 5.0,
  Q_lag5   = Q_tr_kw[idx - 5],
  Q_now_sq = (Q_tr_kw[idx] / 40.0)^2,
  Tamb     = Tamb_tr[idx],
  sin_hr   = sin(2*pi*t_tr_hr[idx]/24),
  cos_hr   = cos(2*pi*t_tr_hr[idx]/24),
  y_fut    = Q_tr_kw[idx + horizon]
)

M_ml <- nrow(df_ml)
n1 <- floor(0.70 * M_ml)
n2 <- floor(0.85 * M_ml)

train_df <- df_ml[1:n1, ]
test_df  <- df_ml[(n2+1):M_ml, ]

# Nonlinear Ridge / Polynomial Regression Model (fast, interpretable, zero dependencies)
ml_fit <- lm(y_fut ~ Q_now + dQ_dt + Q_lag5 + Q_now_sq + I(dQ_dt^2) + Tamb + sin_hr + cos_hr,
             data = train_df)
pred_te <- predict(ml_fit, newdata = test_df)

rmse_ml <- sqrt(mean((test_df$y_fut - pred_te)^2))
mae_ml  <- mean(abs(test_df$y_fut - pred_te))
r2_ml   <- 1 - sum((test_df$y_fut - pred_te)^2) / sum((test_df$y_fut - mean(test_df$y_fut))^2)
hi_mask <- test_df$y_fut >= quantile(test_df$y_fut, 0.90)
tail_rmse <- sqrt(mean((test_df$y_fut[hi_mask] - pred_te[hi_mask])^2))
cat(sprintf("Chronological Test -> RMSE = %.3f kW | MAE = %.3f kW | R^2 = %.4f | Top-10%% Tail RMSE = %.3f kW\n",
            rmse_ml, mae_ml, r2_ml, tail_rmse))

# 24-Hour Closed-Loop ODE Simulator
dt <- 5.0
t_s <- seq(0, 24*3600, by = dt)
t_h <- t_s / 3600.0
N   <- length(t_s)

diu <- 0.62 + 0.20*sin(2*pi*(t_h - 8)/24) + 0.07*sin(2*pi*(t_h - 16)/12)
s1  <- 0.48*exp(-0.5*((t_h - 5.5)/0.55)^2)
s2  <- 0.62*exp(-0.5*((t_h - 13.5)/0.70)^2)
s3  <- 0.55*exp(-0.5*((t_h - 20.0)/0.50)^2)
bst <- 0.25 * as.numeric(t_h >= 13.0 & t_h <= 14.2)
Q_IT <- Q_nom * pmin(pmax(diu + s1 + s2 + s3 + bst, 0.25), 1.60)
T_amb <- 27.0 + 7.5*sin(2*pi*(t_h - 9)/24)

plant_deriv <- function(Tj, Tb, Thx, Q, Tamb, m) {
  m_c <- max(m, 0.05)
  h_c <- h0 * (m_c / m0)^0.8
  Rt  <- R_jc + 1.0 / (h_c * A_s)
  Qjb <- (Tj - Tb) / Rt
  Tcw <- max(18.0, Tamb - 4.0)
  eps <- 1.0 - exp(-UA_hx / (m_c * cp))
  Qrej <- eps * m_c * cp * max(0.0, Tb - Tcw)
  Qls  <- UA_ls * (Tb - Tamb)
  list(dTj = (Q - Qjb)/C_j,
       dTb = (Qjb - m_c*cp*(Tb - Thx) - Qls)/C_b,
       dThx = (m_c*cp*(Tb - Thx) - Qrej)/C_hx,
       Qrej = Qrej)
}

run_sim <- function(mode = "ml_pid") {
  Tj <- numeric(N); Tb <- numeric(N); Thx <- numeric(N)
  md <- numeric(N); Pcool <- numeric(N); pue <- numeric(N)
  Tj[1] <- 54.0; Tb[1] <- 38.0; Thx[1] <- 30.0; md[1] <- 1.0
  int_e <- 0; ef <- 0; ep <- 0; trips <- 0
  lag_k <- max(1, round(300 / dt))
  coefs <- coef(ml_fit)

  for (i in 1:(N-1)) {
    e <- Tb[i] - T_b_sp
    ad <- N_filt * dt / (1 + N_filt * dt)
    ef <- (1 - ad) * ef + ad * ((e - ep) / dt)
    ep <- e

    il <- max(1, i - lag_k)
    dQ_min <- (Q_IT[i] - Q_IT[il]) / ((i - il)*dt/60 + 1e-6) / 1000
    Qn <- Q_IT[i] / 1000; Ql <- Q_IT[il] / 1000
    Q_hat_kw <- sum(coefs * c(1, Qn, dQ_min, Ql, (Qn/40)^2, dQ_min^2,
                              T_amb[i], sin(2*pi*t_h[i]/24), cos(2*pi*t_h[i]/24)))
    Q_hat_w <- max(5000, Q_hat_kw * 1000)

    if (mode == "fixed") {
      u <- 1.65
    } else if (mode == "pid") {
      u_raw <- 1.0 + Kp*e + Ki*int_e + Kd*ef
      u <- min(max(u_raw, 0.20), 2.50)
      int_e <- int_e + (e + Kb_aw*(u - u_raw)) * dt
    } else {
      m_ff <- min(max(Q_hat_w / (cp * 12.0), 0.20), 2.50)
      gs   <- 1.0 + 0.35 * max(0, (Q_hat_w - Q_nom)/Q_nom)
      u_raw <- m_ff + (Kp*gs)*e + Ki*int_e + (Kd*gs)*ef
      u <- min(max(u_raw, 0.20), 2.50)
      int_e <- int_e + (e + Kb_aw*(u - u_raw)) * dt
    }

    if (Tj[i] >= 82.0 || Tb[i] >= 52.0) { u <- 2.50; trips <- trips + 1 }
    md[i] <- u

    k1 <- plant_deriv(Tj[i], Tb[i], Thx[i], Q_IT[i], T_amb[i], u)
    k2 <- plant_deriv(Tj[i]+dt*k1$dTj, Tb[i]+dt*k1$dTb, Thx[i]+dt*k1$dThx, Q_IT[i+1], T_amb[i+1], u)
    Tj[i+1]  <- Tj[i]  + 0.5*dt*(k1$dTj  + k2$dTj)
    Tb[i+1]  <- Tb[i]  + 0.5*dt*(k1$dTb  + k2$dTb)
    Thx[i+1] <- Thx[i] + 0.5*dt*(k1$dThx + k2$dThx)

    Pcool[i] <- 450*(u/1.0)^3 + 0.018*max(0, k1$Qrej) + 350
    pue[i]   <- 1.0 + Pcool[i] / Q_IT[i]
  }
  md[N] <- md[N-1]; Pcool[N] <- Pcool[N-1]; pue[N] <- pue[N-1]
  err_b <- Tb - T_b_sp
  list(Tj=Tj, Tb=Tb, Thx=Thx, md=md, Pcool=Pcool, pue=pue,
       peak_Tj=max(Tj), peak_Tb=max(Tb),
       IAE=sum(abs(err_b))*dt/3600,
       ISE=sum(err_b^2)*dt/3600,
       ITAE=sum(t_h*abs(err_b))*dt/3600,
       cool_kwh=sum(Pcool/1000)*dt/3600,
       mean_pue=mean(pue), trips=trips)
}

r_fix <- run_sim("fixed")
r_pid <- run_sim("pid")
r_ml  <- run_sim("ml_pid")

kpi_tbl <- data.frame(
  Strategy   = c("Fixed Flow", "Classical PID", "ML + PID"),
  Peak_Tj_C  = round(c(r_fix$peak_Tj, r_pid$peak_Tj, r_ml$peak_Tj), 2),
  Peak_Tb_C  = round(c(r_fix$peak_Tb, r_pid$peak_Tb, r_ml$peak_Tb), 2),
  IAE_Ch     = round(c(r_fix$IAE, r_pid$IAE, r_ml$IAE), 2),
  ITAE_Ch2   = round(c(r_fix$ITAE, r_pid$ITAE, r_ml$ITAE), 2),
  Cool_kWh   = round(c(r_fix$cool_kwh, r_pid$cool_kwh, r_ml$cool_kwh), 2),
  Mean_PUE   = round(c(r_fix$mean_pue, r_pid$mean_pue, r_ml$mean_pue), 4),
  Trips      = c(r_fix$trips, r_pid$trips, r_ml$trips)
)
print(kpi_tbl)
write.csv(kpi_tbl, file.path(tab_dir, "controller_kpi_summary.csv"), row.names = FALSE)

# Figure R5: 4-Panel Closed-Loop Comparison
png(file.path(fig_dir, "R5_closed_loop_ml_pid_comparison.png"), width = 1400, height = 900, res = 140)
par(mfrow = c(2, 2), mar = c(5, 5, 4, 2))

plot(t_h, r_fix$Tb, type = "l", col = "gray50", lwd = 2, ylim = c(30, 50),
     xlab = "Time [hours]", ylab = "Bath Temp Tb [degC]", main = "Dielectric Bath Regulation")
lines(t_h, r_pid$Tb, col = "#1f77b4", lwd = 2)
lines(t_h, r_ml$Tb,  col = "#d62728", lwd = 2.4)
abline(h = T_b_sp, col = "#2ca02c", lty = 2, lwd = 1.5)
grid(); legend("topleft", c("Fixed", "PID", "ML+PID", "Setpoint 40C"),
               col = c("gray50", "#1f77b4", "#d62728", "#2ca02c"), lwd = c(2,2,2.4,1.5), lty = c(1,1,1,2), bty = "n")

plot(t_h, r_fix$Tj, type = "l", col = "gray50", lwd = 2, ylim = c(40, 82),
     xlab = "Time [hours]", ylab = "Silicon Junction Tj [degC]", main = "CPU/GPU Junction Temperature")
lines(t_h, r_pid$Tj, col = "#1f77b4", lwd = 2)
lines(t_h, r_ml$Tj,  col = "#d62728", lwd = 2.4)
abline(h = T_j_lim, col = "black", lty = 2, lwd = 1.5)
grid(); legend("topleft", c("Fixed", "PID", "ML+PID", "75C Warning"),
               col = c("gray50", "#1f77b4", "#d62728", "black"), lwd = c(2,2,2.4,1.5), lty = c(1,1,1,2), bty = "n")

plot(t_h, r_fix$md, type = "l", col = "gray50", lwd = 2, ylim = c(0, 2.6),
     xlab = "Time [hours]", ylab = "Mass Flow Rate [kg/s]", main = "CDU Dielectric Pump Flow")
lines(t_h, r_pid$md, col = "#1f77b4", lwd = 2)
lines(t_h, r_ml$md,  col = "#d62728", lwd = 2.4)
grid(); legend("topleft", c("Fixed", "PID", "ML+PID"), col = c("gray50", "#1f77b4", "#d62728"), lwd = 2, bty = "n")

plot(t_h, r_fix$pue, type = "l", col = "gray50", lwd = 2, ylim = c(1.02, 1.15),
     xlab = "Time [hours]", ylab = "Instantaneous PUE [-]", main = "Power Usage Effectiveness (PUE)")
lines(t_h, r_pid$pue, col = "#1f77b4", lwd = 2)
lines(t_h, r_ml$pue,  col = "#d62728", lwd = 2.4)
grid(); legend("topright", c("Fixed", "PID", "ML+PID"), col = c("gray50", "#1f77b4", "#d62728"), lwd = 2, bty = "n")
dev.off()

# Figure R6: ML Prediction Parity & Tail Error Diagnostics
png(file.path(fig_dir, "R6_ml_layer_diagnostics.png"), width = 1350, height = 580, res = 140)
par(mfrow = c(1, 2), mar = c(5, 5, 4, 2))
plot(test_df$y_fut, pred_te, pch = 16, cex = 0.55, col = rgb(0.12, 0.47, 0.71, 0.35),
     xlab = "Actual Future IT Load [kW]", ylab = "ML Predicted Load [kW]",
     main = sprintf("ML Forecast Parity (Chronological Test, R^2 = %.4f)", r2_ml))
abline(0, 1, col = "#d62728", lwd = 2, lty = 2)
grid()

res_vec <- pred_te - test_df$y_fut
hist(res_vec, breaks = 35, col = "#1f77b4", border = "white",
     xlab = "Forecast Residual (Predicted - Actual) [kW]",
     main = sprintf("Residual Distribution (RMSE=%.2f kW, Tail=%.2f kW)", rmse_ml, tail_rmse))
abline(v = 0, col = "#d62728", lwd = 2, lty = 2)
grid()
dev.off()

cat("Control & ML R analysis complete. Figures saved in ./figures/ and tables in ./tables/\n")
