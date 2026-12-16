%% IMMERSION COOLING WITH ML LAYER & PID CONTROLLER — MASTER MATLAB SUITE
% Runs full 24-hour closed-loop thermodynamic simulations comparing:
%   1. Fixed Flow Rate (Baseline)
%   2. Classical PID Controller (with Anti-Windup & Derivative Filter)
%   3. ML-Enhanced PID Controller (Neural Predictive Feedforward + Gain Scheduling)
%
% Also performs:
%   - Linearized State-Space & Frequency-Domain Stability Analysis (Bode/Nyquist)
%   - Dielectric Fluid Comparative Study (EC-100 vs Mineral Oil vs Novec 7100)
%   - Publication-quality multi-panel figures saved to ./figures/
%
% Author: Data Center Immersion Cooling Project (EL_5th_Sem / immersion branch)

clear; clc; close all;
out_dir = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

%% 1. Initialize Parameters & Train ML Predictive Layer
P = immersion_params('EC100');
ml_model = train_ml_thermal_layer(P);
save(fullfile(fileparts(mfilename('fullpath')), 'ml_layer_weights.mat'), 'ml_model', 'P');

%% 2. Define 24-Hour High-Density AI/HPC Workload & Ambient Scenario
dt = 2.0;                         % Integration step [s]
T_sim = 24 * 3600;                % 24 hours [s]
t = (0:dt:T_sim)';
t_hr = t / 3600.0;
N = numel(t);

% Diurnal baseline + 3 sharp AI training/inference workload surges
diurnal = 0.62 + 0.20 * sin(2*pi*(t_hr - 8)/24) + 0.07 * sin(2*pi*(t_hr - 16)/12);
surge1  = 0.48 * exp(-0.5 * ((t_hr - 5.5)  / 0.55).^2);
surge2  = 0.62 * exp(-0.5 * ((t_hr - 13.5) / 0.70).^2);
surge3  = 0.55 * exp(-0.5 * ((t_hr - 20.0) / 0.50).^2);
step_burst = 0.25 * (t_hr >= 13.0 & t_hr <= 14.2); % Sudden step spike

Q_IT = P.Q_nom * min(max(diurnal + surge1 + surge2 + surge3 + step_burst, 0.25), 1.60);
T_amb = 27.0 + 7.5 * sin(2*pi*(t_hr - 9)/24); % Hot afternoon ambient peak (~34.5 C)

%% 3. Run Closed-Loop Simulations for All 3 Strategies
res_fixed = simulate_immersion(P, t, Q_IT, T_amb, 'fixed',  ml_model);
res_pid   = simulate_immersion(P, t, Q_IT, T_amb, 'pid',    ml_model);
res_mlpid = simulate_immersion(P, t, Q_IT, T_amb, 'ml_pid', ml_model);

%% 4. Print Quantitative KPI Summary Table
fprintf('\n================ 24-HOUR IMMERSION COOLING KPI SUMMARY ================\n');
fprintf('%-16s | %8s | %8s | %8s | %9s | %8s | %7s\n', ...
    'Strategy', 'Peak Tj', 'Peak Tb', 'ITAE', 'Cool kWh', 'Mean PUE', 'Trips');
fprintf('%s\n', repmat('-', 1, 78));
strategies = {res_fixed, res_pid, res_mlpid};
names      = {'Fixed Flow', 'Classical PID', 'ML + PID'};
for k = 1:3
    r = strategies{k};
    fprintf('%-16s | %6.2f C | %6.2f C | %8.1f | %9.2f | %8.4f | %7d\n', ...
        names{k}, r.peak_Tj, r.peak_Tb, r.ITAE, r.cooling_kwh, r.mean_pue, r.safety_trips);
end
energy_save_vs_fixed = (res_fixed.cooling_kwh - res_mlpid.cooling_kwh) / res_fixed.cooling_kwh * 100;
energy_save_vs_pid   = (res_pid.cooling_kwh   - res_mlpid.cooling_kwh) / res_pid.cooling_kwh   * 100;
fprintf('ML+PID Cooling Energy Savings: %.2f%% vs Fixed, %.2f%% vs Classical PID\n', ...
    energy_save_vs_fixed, energy_save_vs_pid);

%% 5. Figure 1: Thermal & Control Dynamics Comparison (4-Panel)
fig1 = figure('Color', 'w', 'Position', [80 80 1280 820]);

subplot(2,2,1);
plot(t_hr, Q_IT/1000, 'k-', 'LineWidth', 1.8); hold on;
plot(t_hr, res_mlpid.Q_pred/1000, 'c--', 'LineWidth', 1.4);
ylabel('IT Power [kW]'); xlabel('Time [hours]');
title('AI/HPC Rack Workload & ML 10-min Forecast');
legend('Actual Q_{IT}', 'ML Forecast \hat{Q}_{IT}', 'Location', 'northwest');
grid on; xlim([0 24]);

subplot(2,2,2);
plot(t_hr, res_fixed.T_b, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.5); hold on;
plot(t_hr, res_pid.T_b,   'b-', 'LineWidth', 1.6);
plot(t_hr, res_mlpid.T_b, 'r-', 'LineWidth', 2.0);
yline(P.T_b_sp, 'g--', 'LineWidth', 1.2);
yline(P.T_b_trip, 'm:', 'LineWidth', 1.4);
ylabel('Dielectric Bath Temp T_b [^\circC]'); xlabel('Time [hours]');
title('Bulk Dielectric Bath Temperature Regulation');
legend('Fixed Flow', 'Classical PID', 'ML + PID', 'Setpoint (40^\circC)', 'Trip Limit', 'Location', 'northwest');
grid on; xlim([0 24]);

subplot(2,2,3);
plot(t_hr, res_fixed.T_j, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.5); hold on;
plot(t_hr, res_pid.T_j,   'b-', 'LineWidth', 1.6);
plot(t_hr, res_mlpid.T_j, 'r-', 'LineWidth', 2.0);
yline(P.T_j_limit, 'k--', 'LineWidth', 1.2);
ylabel('CPU/GPU Junction Temp T_j [^\circC]'); xlabel('Time [hours]');
title('Server Silicon Junction Temperature & Safety Margin');
legend('Fixed Flow', 'Classical PID', 'ML + PID', 'Warning Limit (75^\circC)', 'Location', 'northwest');
grid on; xlim([0 24]);

subplot(2,2,4);
plot(t_hr, res_fixed.m_dot, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.5); hold on;
plot(t_hr, res_pid.m_dot,   'b-', 'LineWidth', 1.6);
plot(t_hr, res_mlpid.m_dot, 'r-', 'LineWidth', 2.0);
plot(t_hr, res_mlpid.m_ff,  'g:', 'LineWidth', 1.5);
ylabel('Dielectric Flow Rate [kg/s]'); xlabel('Time [hours]');
title('CDU Pump Flow Actuation & ML Feedforward');
legend('Fixed Flow', 'Classical PID', 'ML + PID Total', 'ML Feedforward', 'Location', 'northwest');
grid on; xlim([0 24]);

sgtitle('Single-Phase Immersion Cooling: Fixed vs Classical PID vs ML-Enhanced PID', 'FontWeight', 'bold', 'FontSize', 14);
saveas(fig1, fullfile(out_dir, 'fig1_thermal_control_comparison.png'));

%% 6. Figure 2: Energy Efficiency, PUE & Pump Power Breakdown
fig2 = figure('Color', 'w', 'Position', [100 100 1200 520]);

subplot(1,3,1);
plot(t_hr, res_fixed.P_cool/1000, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.6); hold on;
plot(t_hr, res_pid.P_cool/1000,   'b-', 'LineWidth', 1.6);
plot(t_hr, res_mlpid.P_cool/1000, 'r-', 'LineWidth', 2.0);
xlabel('Time [hours]'); ylabel('Cooling Power [kW]');
title('Instantaneous Cooling Overhead');
legend('Fixed', 'PID', 'ML + PID', 'Location', 'northwest'); grid on; xlim([0 24]);

subplot(1,3,2);
plot(t_hr, res_fixed.pue, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.6); hold on;
plot(t_hr, res_pid.pue,   'b-', 'LineWidth', 1.6);
plot(t_hr, res_mlpid.pue, 'r-', 'LineWidth', 2.0);
xlabel('Time [hours]'); ylabel('Instantaneous PUE [-]');
title('Power Usage Effectiveness (PUE)');
legend('Fixed', 'PID', 'ML + PID', 'Location', 'northeast'); grid on; xlim([0 24]);

subplot(1,3,3);
bar_vals = [res_fixed.cooling_kwh, res_pid.cooling_kwh, res_mlpid.cooling_kwh];
b = bar(bar_vals, 'FaceColor', 'flat');
b.CData(1,:) = [0.55 0.55 0.55];
b.CData(2,:) = [0.20 0.45 0.85];
b.CData(3,:) = [0.85 0.25 0.20];
set(gca, 'XTickLabel', {'Fixed Flow', 'Classical PID', 'ML + PID'});
ylabel('24h Cooling Energy [kWh]');
title('Total Daily Cooling Energy');
grid on;
for i = 1:3
    text(i, bar_vals(i) + 0.8, sprintf('%.1f kWh', bar_vals(i)), 'HorizontalAlignment', 'center', 'FontWeight', 'bold');
end

sgtitle('Immersion Cooling Energy & PUE Performance', 'FontWeight', 'bold', 'FontSize', 14);
saveas(fig2, fullfile(out_dir, 'fig2_energy_pue_analysis.png'));

%% 7. Figure 3: Linearized Frequency-Domain & Stability Analysis (Bode + Nyquist)
% Linearize 3-state immersion plant around nominal operating point (40 kW, m_dot=1.2 kg/s)
m0 = 1.2; T_amb0 = 28.0; T_cw0 = T_amb0 - 4.0;
h_eff = P.h0 * (m0 / P.m_dot0)^0.8;
R_tot = P.R_jc + 1/(h_eff * P.A_surf);
eps0  = 1 - exp(-P.UA_hx / (m0 * P.cp));

% Steady-state equilibrium
T_b0  = T_cw0 + P.Q_nom / (eps0 * m0 * P.cp);
T_hx0 = T_b0 - P.Q_nom / (m0 * P.cp);
T_j0  = T_b0 + P.Q_nom * R_tot;

% Jacobian A (3x3) and input matrix B_u (3x1 for flow rate m_dot)
A = [ -1/(P.C_j*R_tot),   1/(P.C_j*R_tot),                                  0;
       1/(P.C_b*R_tot),  -(1/(P.C_b*R_tot) + m0*P.cp/P.C_b + P.U_loss*P.A_tank/P.C_b),  m0*P.cp/P.C_b;
       0,                 (1 - eps0)*m0*P.cp/P.C_hx,                        -m0*P.cp/P.C_hx ];

% Partial derivative w.r.t. flow rate m_dot (negative gain: higher flow -> lower T_b)
dR_dm = -(0.8 / m0) * (1 / (h_eff * P.A_surf));
dQjb_dm = -(T_j0 - T_b0) / (R_tot^2) * dR_dm;
B_u = [ -dQjb_dm / P.C_j;
         (dQjb_dm - P.cp*(T_b0 - T_hx0)) / P.C_b;
         (P.cp*(T_b0 - T_hx0) - P.cp*eps0*(T_b0 - T_cw0)) / P.C_hx ];
C_out = [0, 1, 0]; % Output: T_b

w = logspace(-5, -1, 400);
G_jw = zeros(size(w));
L_jw = zeros(size(w));
for i = 1:numel(w)
    s = 1j * w(i);
    G_jw(i) = -C_out * ((s*eye(3) - A) \ B_u); % Positive sign convention for negative feedback
    C_pid = P.Kp + P.Ki / s + P.Kd * (s * P.N_filt / (s + P.N_filt));
    L_jw(i) = C_pid * G_jw(i);
end

fig3 = figure('Color', 'w', 'Position', [120 120 1200 540]);
subplot(2,2,1);
semilogx(w, 20*log10(abs(L_jw)), 'b-', 'LineWidth', 1.8); hold on;
yline(0, 'r--'); grid on;
ylabel('Magnitude [dB]'); title('Open-Loop Bode Magnitude |C(j\omega)G(j\omega)|');

subplot(2,2,3);
semilogx(w, unwrap(angle(L_jw))*180/pi, 'b-', 'LineWidth', 1.8); hold on;
yline(-180, 'r--'); grid on;
ylabel('Phase [deg]'); xlabel('Frequency \omega [rad/s]');
title('Open-Loop Bode Phase');

subplot(1,2,2);
plot(real(L_jw), imag(L_jw), 'b-', 'LineWidth', 1.8); hold on;
plot(real(L_jw), -imag(L_jw), 'b--', 'LineWidth', 1.0);
plot(-1, 0, 'rx', 'MarkerSize', 12, 'LineWidth', 2.5);
th = linspace(0, 2*pi, 200);
plot(cos(th), sin(th), 'k:', 'LineWidth', 1.0);
xlabel('Real(L(j\omega))'); ylabel('Imag(L(j\omega))');
title('Nyquist Stability Diagram (Open-Loop L(j\omega))');
legend('L(j\omega) (\omega>0)', 'Conjugate', 'Critical Point (-1,0)', 'Unit Circle');
grid on; axis equal; xlim([-2.5 2.5]); ylim([-2.5 2.5]);

sgtitle('Linearized Control Stability Analysis of Immersion Tank + PID Loop', 'FontWeight', 'bold', 'FontSize', 14);
saveas(fig3, fullfile(out_dir, 'fig3_bode_nyquist_stability.png'));

%% 8. Figure 4: Dielectric Fluid Comparison (EC-100 vs Mineral Oil vs Novec 7100)
fluids = {'EC100', 'MineralOil', 'Novec7100'};
f_Tj_peak = zeros(1,3); f_Tb_peak = zeros(1,3); f_kwh = zeros(1,3); f_pue = zeros(1,3);
f_Tj_trace = zeros(N, 3);

for k = 1:3
    Pf = immersion_params(fluids{k});
    rf = simulate_immersion(Pf, t, Q_IT, T_amb, 'ml_pid', ml_model);
    f_Tj_peak(k) = rf.peak_Tj;
    f_Tb_peak(k) = rf.peak_Tb;
    f_kwh(k)     = rf.cooling_kwh;
    f_pue(k)     = rf.mean_pue;
    f_Tj_trace(:, k) = rf.T_j;
end

fig4 = figure('Color', 'w', 'Position', [140 140 1200 500]);
subplot(1,2,1);
plot(t_hr, f_Tj_trace(:,1), 'b-', 'LineWidth', 1.8); hold on;
plot(t_hr, f_Tj_trace(:,2), 'm--', 'LineWidth', 1.6);
plot(t_hr, f_Tj_trace(:,3), 'g-', 'LineWidth', 2.0);
yline(75, 'r:', 'LineWidth', 1.4);
xlabel('Time [hours]'); ylabel('Junction Temp T_j [^\circC]');
title('Dielectric Fluid Thermal Performance (ML+PID)');
legend('EC-100 Hydrocarbon', 'Mineral Oil', 'Novec 7100 (Two-Phase)', '75^\circC Limit', 'Location', 'northwest');
grid on; xlim([0 24]);

subplot(1,2,2);
bar([f_Tj_peak; f_Tb_peak]');
set(gca, 'XTickLabel', {'EC-100', 'Mineral Oil', 'Novec 7100'});
ylabel('Peak Temperature [^\circC]');
title('Peak Junction & Bath Temperatures by Fluid');
legend('Peak T_j (Silicon)', 'Peak T_b (Bath)', 'Location', 'northeast');
grid on;

sgtitle('Dielectric Fluid Trade-Off Analysis (Single-Phase vs Two-Phase)', 'FontWeight', 'bold', 'FontSize', 14);
saveas(fig4, fullfile(out_dir, 'fig4_dielectric_fluid_comparison.png'));

%% 9. Figure 5: ML Predictive Layer Diagnostics
fig5 = figure('Color', 'w', 'Position', [160 160 1200 460]);
subplot(1,3,1);
semilogy(ml_model.train_loss, 'b-', 'LineWidth', 1.6); hold on;
semilogy(ml_model.val_loss, 'r--', 'LineWidth', 1.6);
xlabel('Epoch'); ylabel('Normalized MSE Loss');
title('MLP Training & Validation Convergence');
legend('Train', 'Validation'); grid on;

subplot(1,3,2);
scatter(ml_model.test_actual_kw, ml_model.test_pred_kw, 10, 'b', 'filled', 'MarkerFaceAlpha', 0.35); hold on;
lims = [min(ml_model.test_actual_kw), max(ml_model.test_actual_kw)];
plot(lims, lims, 'r--', 'LineWidth', 1.8);
xlabel('Actual Future IT Load [kW]'); ylabel('ML Predicted Load [kW]');
title(sprintf('Chronological Test Parity (R^2 = %.4f)', ml_model.metrics.mlp_r2));
grid on;

subplot(1,3,3);
res_err = ml_model.test_pred_kw - ml_model.test_actual_kw;
histogram(res_err, 35, 'FaceColor', [0.2 0.55 0.85], 'EdgeColor', 'none');
xlabel('Prediction Residual [kW]'); ylabel('Frequency');
title(sprintf('Residual Distribution (RMSE = %.2f kW)', ml_model.metrics.mlp_rmse_kw));
grid on;

sgtitle('ML Predictive Layer Validation & Safety Diagnostics', 'FontWeight', 'bold', 'FontSize', 14);
saveas(fig5, fullfile(out_dir, 'fig5_ml_layer_diagnostics.png'));

fprintf('\nAll 5 MATLAB figures saved to: %s\n', out_dir);

%% ========================================================================
%  LOCAL FUNCTION: 3-State Immersion Tank + Controller Simulator (RK2)
%% ========================================================================
function res = simulate_immersion(P, t, Q_IT, T_amb, mode, ml_model)
    N = numel(t);
    dt = t(2) - t(1);
    t_hr = t / 3600.0;

    T_j   = zeros(N, 1); T_j(1)  = 54.0;
    T_b   = zeros(N, 1); T_b(1)  = 38.0;
    T_hx  = zeros(N, 1); T_hx(1) = 30.0;
    m_dot = zeros(N, 1); m_dot(1) = P.m_dot0;
    m_ff  = zeros(N, 1);
    Q_pred = zeros(N, 1); Q_pred(1) = Q_IT(1);
    P_cool = zeros(N, 1);
    pue    = zeros(N, 1);

    int_e = 0.0;
    e_filt = 0.0;
    e_prev = 0.0;
    trips = 0;

    % Lookback index for 5-min slope (300 s)
    lag_steps = max(1, round(300 / dt));

    for i = 1:N-1
        e = T_b(i) - P.T_b_sp; % Positive when bath is hotter than setpoint

        % ML Predictive Layer (10-min lookahead)
        i_lag = max(1, i - lag_steps);
        dQ_dt_min = (Q_IT(i) - Q_IT(i_lag)) / ((i - i_lag)*dt/60 + 1e-6);
        dTb_dt_min = (T_b(i) - T_b(i_lag)) / ((i - i_lag)*dt/60 + 1e-6);
        x_feat = [Q_IT(i)/1000, dQ_dt_min/1000, Q_IT(i_lag)/1000, ...
                  T_b(i), dTb_dt_min, T_amb(i), ...
                  sin(2*pi*t_hr(i)/24), cos(2*pi*t_hr(i)/24)];
        Q_hat_w = max(5000, ml_model.predict_kw(x_feat) * 1000.0);
        Q_pred(i) = Q_hat_w;

        % Filtered derivative
        alpha_d = P.N_filt * dt / (1 + P.N_filt * dt);
        de_dt = (e - e_prev) / dt;
        e_filt = (1 - alpha_d) * e_filt + alpha_d * de_dt;
        e_prev = e;

        switch mode
            case 'fixed'
                u_cmd = P.m_dot_fixed;
                m_ff(i) = P.m_dot_fixed;
            case 'pid'
                u_raw = P.m_dot0 + P.Kp * e + P.Ki * int_e + P.Kd * e_filt;
                u_cmd = min(max(u_raw, P.m_dot_min), P.m_dot_max);
                % Back-calculation anti-windup
                int_e = int_e + (e + P.Kb_aw * (u_cmd - u_raw)) * dt;
                m_ff(i) = P.m_dot0;
            case 'ml_pid'
                % Physics-informed feedforward from ML load forecast
                m_ff_i = Q_hat_w / (P.cp * P.dT_target_ff);
                m_ff(i) = min(max(m_ff_i, P.m_dot_min), P.m_dot_max);
                % Adaptive gain scheduling under predicted high-load bursts
                g_sched = 1.0 + P.ml_gain_sched * max(0.0, (Q_hat_w - P.Q_nom)/P.Q_nom);
                u_raw = m_ff(i) + (P.Kp * g_sched) * e + P.Ki * int_e + (P.Kd * g_sched) * e_filt;
                u_cmd = min(max(u_raw, P.m_dot_min), P.m_dot_max);
                int_e = int_e + (e + P.Kb_aw * (u_cmd - u_raw)) * dt;
        end

        % Safety Interlock Layer
        if T_j(i) >= P.T_j_trip || T_b(i) >= P.T_b_trip
            u_cmd = P.m_dot_max;
            trips = trips + 1;
        end
        m_dot(i) = u_cmd;

        % Plant ODE Derivatives (3 coupled states)
        [dTj, dTb, dThx, Q_rej] = plant_ode(P, T_j(i), T_b(i), T_hx(i), Q_IT(i), T_amb(i), u_cmd);

        % Heun / RK2 integration step
        Tj_p  = T_j(i)  + dt * dTj;
        Tb_p  = T_b(i)  + dt * dTb;
        Thx_p = T_hx(i) + dt * dThx;
        [dTj2, dTb2, dThx2, ~] = plant_ode(P, Tj_p, Tb_p, Thx_p, Q_IT(i+1), T_amb(i+1), u_cmd);

        T_j(i+1)  = T_j(i)  + 0.5 * dt * (dTj  + dTj2);
        T_b(i+1)  = T_b(i)  + 0.5 * dt * (dTb  + dTb2);
        T_hx(i+1) = T_hx(i) + 0.5 * dt * (dThx + dThx2);

        % Two-phase boiling clamp at saturation temperature
        if P.two_phase && T_b(i+1) > P.T_boil
            T_b(i+1) = P.T_boil;
        end

        % Power & PUE calculation
        P_pump = P.P_pump0 * (u_cmd / P.m_dot0)^3;
        P_fan  = P.k_fan * max(0.0, Q_rej);
        P_cool(i) = P_pump + P_fan + P.P_aux;
        pue(i) = 1.0 + P_cool(i) / Q_IT(i);
    end
    m_dot(N) = m_dot(N-1); m_ff(N) = m_ff(N-1);
    Q_pred(N) = Q_pred(N-1); P_cool(N) = P_cool(N-1); pue(N) = pue(N-1);

    res.T_j = T_j; res.T_b = T_b; res.T_hx = T_hx;
    res.m_dot = m_dot; res.m_ff = m_ff; res.Q_pred = Q_pred;
    res.P_cool = P_cool; res.pue = pue;
    res.peak_Tj = max(T_j);
    res.peak_Tb = max(T_b);
    res.ITAE = trapz(t_hr, t_hr .* abs(T_b - P.T_b_sp));
    res.cooling_kwh = trapz(t_hr, P_cool / 1000.0);
    res.mean_pue = mean(pue);
    res.safety_trips = trips;
end

function [dTj, dTb, dThx, Q_rej] = plant_ode(P, Tj, Tb, Thx, Q_IT, T_amb, m_dot)
    h_conv = P.h0 * (max(m_dot, 0.05) / P.m_dot0)^0.8;
    R_tot  = P.R_jc + 1.0 / (h_conv * P.A_surf);
    Q_jb   = (Tj - Tb) / R_tot;

    T_cw   = max(18.0, T_amb - 4.0);
    eps_hx = 1.0 - exp(-P.UA_hx / (max(m_dot, 0.05) * P.cp));
    Q_rej  = eps_hx * m_dot * P.cp * max(0.0, Tb - T_cw);
    Q_loss = P.U_loss * P.A_tank * (Tb - T_amb);

    dTj  = (Q_IT - Q_jb) / P.C_j;
    dTb  = (Q_jb - m_dot * P.cp * (Tb - Thx) - Q_loss) / P.C_b;
    dThx = (m_dot * P.cp * (Tb - Thx) - Q_rej) / P.C_hx;
end
