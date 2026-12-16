%% RUN_SIMULINK_COMPARISON
% Builds and executes the Simulink model `immersion_cooling_ml_pid.slx`
% and generates comparison plots from logged Simulink Timeseries data.

clear; clc; close all;

model_name = 'immersion_cooling_ml_pid';
build_immersion_simulink(model_name);

fprintf('Running 24-hour Simulink simulation of ML + PID Immersion Cooling...\n');
simOut = sim(model_name);

t_hr   = sim_states.Time / 3600.0;
states = sim_states.Data; % [T_j, T_b, T_hx]
m_dot  = sim_m_dot.Data;
pue    = sim_pue.Data;

figure('Color', 'w', 'Position', [100 100 1150 680]);
subplot(3,1,1);
plot(t_hr, states(:,1), 'r-', 'LineWidth', 1.8); hold on;
plot(t_hr, states(:,2), 'b-', 'LineWidth', 1.8);
plot(t_hr, states(:,3), 'c-', 'LineWidth', 1.5);
yline(40.0, 'g--', 'LineWidth', 1.2);
yline(75.0, 'k:', 'LineWidth', 1.2);
ylabel('Temperature [^\circC]');
title('Simulink 3-State Immersion Tank Thermal Response (ML + PID)');
legend('Die Junction T_j', 'Dielectric Bath T_b', 'HX Return T_{hx}', 'Bath Setpoint (40^\circC)', 'Die Warning (75^\circC)');
grid on; xlim([0 24]);

subplot(3,1,2);
plot(t_hr, m_dot, 'm-', 'LineWidth', 1.8);
ylabel('Mass Flow [kg/s]');
title('CDU Dielectric Pump Mass Flow Rate (ML Feedforward + Anti-Windup PID)');
grid on; xlim([0 24]);

subplot(3,1,3);
plot(t_hr, pue, 'Color', [0.1 0.6 0.3], 'LineWidth', 1.8);
ylabel('PUE [-]'); xlabel('Time [hours]');
title(sprintf('Instantaneous PUE (Mean = %.4f)', mean(pue)));
grid on; xlim([0 24]);

fprintf('Simulink Run Complete | Peak Tj = %.2f C | Peak Tb = %.2f C | Mean PUE = %.4f\n', ...
    max(states(:,1)), max(states(:,2)), mean(pue));
