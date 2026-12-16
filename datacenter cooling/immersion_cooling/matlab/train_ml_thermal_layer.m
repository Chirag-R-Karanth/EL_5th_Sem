function ml_model = train_ml_thermal_layer(P)
% TRAIN_ML_THERMAL_LAYER Trains a lightweight pure-MATLAB ML predictive layer
% (1-hidden-layer MLP + Ridge Regression comparison) to forecast short-horizon
% IT thermal load Q_IT(t + horizon) and bath temperature trend.
%
% Uses a STRICT CHRONOLOGICAL train/validation/test split (70% / 15% / 15%)
% to avoid temporal data leakage. Requires NO external MATLAB toolboxes.

if nargin < 1
    P = immersion_params('EC100');
end

rng(42); % Reproducible training

%% 1. Generate Multi-Day Operational Telemetry (5 days, 1-min resolution)
dt_min = 1.0;
n_days = 5;
N = n_days * 24 * 60;
t_hr = (0:N-1)' * (dt_min / 60);

% Realistic diurnal + AI training job bursts + stochastic micro-fluctuations
diurnal = 0.65 + 0.22 * sin(2*pi*(t_hr - 8)/24) + 0.08 * sin(2*pi*(t_hr - 15)/12);
bursts = zeros(N, 1);
burst_centers = [6.5, 14.0, 21.5, 31.0, 40.5, 55.0, 68.0, 82.5, 96.0, 108.5];
burst_widths  = [1.2, 1.8,  1.0,  2.0,  1.5,  1.4,  2.2,  1.1,  1.6,  1.9];
burst_amps    = [0.35, 0.45, 0.30, 0.50, 0.40, 0.42, 0.48, 0.35, 0.44, 0.52];
for k = 1:numel(burst_centers)
    bursts = bursts + burst_amps(k) * exp(-0.5 * ((t_hr - burst_centers(k)) / burst_widths(k)).^2);
end

noise = 0.025 * randn(N, 1);
% Smooth AR(1) noise
for i = 2:N
    noise(i) = 0.85 * noise(i-1) + 0.15 * noise(i);
end

Q_IT = P.Q_nom * min(max(diurnal + bursts + noise, 0.25), 1.60); % [W]
T_amb = 28.0 + 6.5 * sin(2*pi*(t_hr - 9)/24) + 0.4 * randn(N, 1);

% Approximate bath temp proxy for feature construction
T_b_proxy = 36.0 + 0.00018 * (Q_IT - P.Q_nom) + 0.28 * (T_amb - 28.0);
for i = 2:N
    T_b_proxy(i) = 0.94 * T_b_proxy(i-1) + 0.06 * T_b_proxy(i);
end

%% 2. Feature Engineering (Forecast horizon = 10 minutes ahead)
horizon = 10; % steps (10 min ahead)
idx = (6:(N - horizon))';

dQ_dt = (Q_IT(idx) - Q_IT(idx - 5)) / 5.0;       % 5-min load ramp rate
Q_lag5 = Q_IT(idx - 5);
dTb_dt = (T_b_proxy(idx) - T_b_proxy(idx - 5)) / 5.0;

X_raw = [ ...
    Q_IT(idx) / 1000.0, ...         % Current IT power [kW]
    dQ_dt / 1000.0, ...             % Power ramp rate [kW/min]
    Q_lag5 / 1000.0, ...            % Lagged power [kW]
    T_b_proxy(idx), ...             % Current bath temp [degC]
    dTb_dt, ...                     % Bath temp slope [degC/min]
    T_amb(idx), ...                 % Ambient temp [degC]
    sin(2*pi*t_hr(idx)/24), ...     % Diurnal sine
    cos(2*pi*t_hr(idx)/24) ...      % Diurnal cosine
];
y_raw = Q_IT(idx + horizon) / 1000.0; % Target: Future IT Power [kW]

%% 3. Chronological Train / Validation / Test Split (70 / 15 / 15)
M = size(X_raw, 1);
n_tr  = floor(0.70 * M);
n_val = floor(0.85 * M);

X_tr  = X_raw(1:n_tr, :);        y_tr  = y_raw(1:n_tr);
X_val = X_raw(n_tr+1:n_val, :);  y_val = y_raw(n_tr+1:n_val);
X_te  = X_raw(n_val+1:end, :);   y_te  = y_raw(n_val+1:end);

% Standardize using TRAINING statistics ONLY
mu_X = mean(X_tr, 1);
sd_X = std(X_tr, 0, 1) + 1e-8;
mu_y = mean(y_tr);
sd_y = std(y_tr) + 1e-8;

Xn_tr  = (X_tr  - mu_X) ./ sd_X;  yn_tr  = (y_tr  - mu_y) / sd_y;
Xn_val = (X_val - mu_X) ./ sd_X;  yn_val = (y_val - mu_y) / sd_y;
Xn_te  = (X_te  - mu_X) ./ sd_X;

%% 4. Baseline Model: Ridge Regression
lambda = 1.0;
d = size(Xn_tr, 2);
Phi_tr = [ones(size(Xn_tr,1),1), Xn_tr];
Phi_te = [ones(size(Xn_te,1),1), Xn_te];
w_ridge = (Phi_tr' * Phi_tr + lambda * eye(d+1)) \ (Phi_tr' * yn_tr);
yhat_ridge_te = (Phi_te * w_ridge) * sd_y + mu_y;

%% 5. Primary ML Layer: 1-Hidden-Layer MLP (tanh) trained with Adam
n_hidden = 16;
W1 = 0.25 * randn(d, n_hidden);
b1 = zeros(1, n_hidden);
W2 = 0.25 * randn(n_hidden, 1);
b2 = 0.0;

lr = 0.015;
l2_reg = 1e-4;
epochs = 260;
beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8;

mW1 = zeros(size(W1)); vW1 = zeros(size(W1));
mb1 = zeros(size(b1)); vb1 = zeros(size(b1));
mW2 = zeros(size(W2)); vW2 = zeros(size(W2));
mb2 = 0; vb2 = 0;

train_loss = zeros(epochs, 1);
val_loss   = zeros(epochs, 1);
n_samples  = size(Xn_tr, 1);

for ep = 1:epochs
    % Forward pass
    Z1 = Xn_tr * W1 + b1;
    A1 = tanh(Z1);
    Yhat = A1 * W2 + b2;
    err = Yhat - yn_tr;
    train_loss(ep) = mean(err.^2);

    % Validation loss
    A1_v = tanh(Xn_val * W1 + b1);
    err_v = (A1_v * W2 + b2) - yn_val;
    val_loss(ep) = mean(err_v.^2);

    % Backpropagation
    dY = (2.0 / n_samples) * err;
    gW2 = A1' * dY + l2_reg * W2;
    gb2 = sum(dY);
    dA1 = dY * W2';
    dZ1 = dA1 .* (1 - A1.^2);
    gW1 = Xn_tr' * dZ1 + l2_reg * W1;
    gb1 = sum(dZ1, 1);

    % Adam updates
    mW1 = beta1*mW1 + (1-beta1)*gW1; vW1 = beta2*vW1 + (1-beta2)*(gW1.^2);
    mb1 = beta1*mb1 + (1-beta1)*gb1; vb1 = beta2*vb1 + (1-beta2)*(gb1.^2);
    mW2 = beta1*mW2 + (1-beta1)*gW2; vW2 = beta2*vW2 + (1-beta2)*(gW2.^2);
    mb2 = beta1*mb2 + (1-beta1)*gb2; vb2 = beta2*vb2 + (1-beta2)*(gb2.^2);

    W1 = W1 - lr * (mW1/(1-beta1^ep)) ./ (sqrt(vW1/(1-beta2^ep)) + eps_a);
    b1 = b1 - lr * (mb1/(1-beta1^ep)) ./ (sqrt(vb1/(1-beta2^ep)) + eps_a);
    W2 = W2 - lr * (mW2/(1-beta1^ep)) ./ (sqrt(vW2/(1-beta2^ep)) + eps_a);
    b2 = b2 - lr * (mb2/(1-beta1^ep)) ./ (sqrt(vb2/(1-beta2^ep)) + eps_a);
end

% Test set predictions
yhat_mlp_te = (tanh(Xn_te * W1 + b1) * W2 + b2) * sd_y + mu_y;

%% 6. Evaluation Metrics (Including High-Load Tail Error for Thermal Safety)
rmse = @(a,b) sqrt(mean((a - b).^2));
mae  = @(a,b) mean(abs(a - b));
r2   = @(a,b) 1 - sum((a - b).^2) / sum((a - mean(a)).^2);

high_mask = y_te >= prctile(y_te, 90);

ml_model.W1 = W1; ml_model.b1 = b1;
ml_model.W2 = W2; ml_model.b2 = b2;
ml_model.w_ridge = w_ridge;
ml_model.mu_X = mu_X; ml_model.sd_X = sd_X;
ml_model.mu_y = mu_y; ml_model.sd_y = sd_y;
ml_model.train_loss = train_loss;
ml_model.val_loss   = val_loss;

ml_model.metrics.mlp_rmse_kw       = rmse(y_te, yhat_mlp_te);
ml_model.metrics.mlp_mae_kw        = mae(y_te, yhat_mlp_te);
ml_model.metrics.mlp_r2            = r2(y_te, yhat_mlp_te);
ml_model.metrics.mlp_tail_rmse_kw  = rmse(y_te(high_mask), yhat_mlp_te(high_mask));
ml_model.metrics.ridge_rmse_kw     = rmse(y_te, yhat_ridge_te);
ml_model.metrics.ridge_r2          = r2(y_te, yhat_ridge_te);
ml_model.metrics.persist_rmse_kw   = rmse(y_te, X_te(:,1));

ml_model.test_actual_kw = y_te;
ml_model.test_pred_kw   = yhat_mlp_te;
ml_model.test_ridge_kw  = yhat_ridge_te;
ml_model.predict_kw = @(x_row) (tanh(((x_row - mu_X) ./ sd_X) * W1 + b1) * W2 + b2) * sd_y + mu_y;

fprintf('=== ML Thermal Load Predictor (10-min Horizon, Chronological Test) ===\n');
fprintf('Persistence RMSE : %.3f kW\n', ml_model.metrics.persist_rmse_kw);
fprintf('Ridge Reg   RMSE : %.3f kW | R^2 = %.4f\n', ml_model.metrics.ridge_rmse_kw, ml_model.metrics.ridge_r2);
fprintf('MLP Layer   RMSE : %.3f kW | MAE = %.3f kW | R^2 = %.4f\n', ...
    ml_model.metrics.mlp_rmse_kw, ml_model.metrics.mlp_mae_kw, ml_model.metrics.mlp_r2);
fprintf('MLP Top-10%% Tail RMSE (Thermal Safety): %.3f kW\n', ml_model.metrics.mlp_tail_rmse_kw);

end
