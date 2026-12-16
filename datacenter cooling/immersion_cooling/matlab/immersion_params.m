function P = immersion_params(fluid_name)
% IMMERSION_PARAMS Unified physical, thermal, and control parameters for
% single-phase and two-phase immersion cooling of a high-density AI/HPC rack.
%
% Usage:
%   P = immersion_params();            % Default: 'EC100' (Engineered Hydrocarbon)
%   P = immersion_params('MineralOil');
%   P = immersion_params('Novec7100');

if nargin < 1 || isempty(fluid_name)
    fluid_name = 'EC100';
end

P.fluid_name = fluid_name;

%% 1. Dielectric Fluid Thermophysical Properties
switch lower(fluid_name)
    case {'ec100', 'hydrocarbon', 'synthetic'}
        P.fluid_label = 'Engineered Hydrocarbon (EC-100)';
        P.rho   = 810.0;      % Density [kg/m^3]
        P.cp    = 2150.0;     % Specific heat capacity [J/(kg*K)]
        P.k_f   = 0.138;      % Thermal conductivity [W/(m*K)]
        P.mu    = 0.0085;     % Dynamic viscosity [Pa*s]
        P.h0    = 650.0;      % Reference convective HTC at m_dot0 [W/(m^2*K)]
        P.two_phase = false;
        P.T_boil = 260.0;     % Boiling point [degC]
        P.h_fg   = 0.0;       % Latent heat (single-phase) [J/kg]
    case {'mineraloil', 'mineral_oil', 'oil'}
        P.fluid_label = 'Technical Mineral Oil';
        P.rho   = 850.0;
        P.cp    = 1950.0;
        P.k_f   = 0.130;
        P.mu    = 0.0160;
        P.h0    = 480.0;
        P.two_phase = false;
        P.T_boil = 280.0;
        P.h_fg   = 0.0;
    case {'novec7100', 'novec', 'two_phase'}
        P.fluid_label = '3M Novec 7100 (Two-Phase)';
        P.rho   = 1510.0;
        P.cp    = 1183.0;
        P.k_f   = 0.069;
        P.mu    = 0.00058;
        P.h0    = 2800.0;     % Enhanced nucleate boiling HTC [W/(m^2*K)]
        P.two_phase = true;
        P.T_boil = 61.0;
        P.h_fg   = 111600.0;  % Latent heat of vaporization [J/kg]
    otherwise
        error('Unknown fluid_name: %s. Use EC100, MineralOil, or Novec7100.', fluid_name);
end

% Dimensionless Prandtl number
P.Pr = P.cp * P.mu / P.k_f;

%% 2. Tank, Server Rack & Heat Exchanger Geometry
P.L_tank = 1.40;              % Tank length [m]
P.W_tank = 0.70;              % Tank width [m]
P.H_tank = 0.85;              % Tank height [m]
P.V_fluid = 0.65;             % Active dielectric fluid volume [m^3] (650 L)
P.A_tank  = 2*(P.L_tank*P.W_tank + P.L_tank*P.H_tank + P.W_tank*P.H_tank);
P.U_loss  = 2.6;              % Insulated tank wall heat loss coeff [W/(m^2*K)]

P.Q_nom   = 40000.0;          % Nominal IT rack power [W] (40 kW)
P.Q_max   = 65000.0;          % Peak AI/GPU burst power [W] (65 kW)
P.A_surf  = 12.0;             % Aggregate server wetted heatsink area [m^2]
P.R_jc    = 0.00025;          % Effective aggregate die-to-case resistance [K/W]
P.m_dot0  = 1.0;              % Reference mass flow rate [kg/s]

% Lumped Thermal Capacitances [J/K]
P.C_j  = 18000.0;             % Server silicon + copper spreaders [J/K]
P.C_b  = P.rho * P.V_fluid * P.cp; % Bulk dielectric fluid bath [J/K]
P.C_hx = 85000.0;             % Plate heat exchanger + manifold [J/K]

% Plate Heat Exchanger (CDU)
P.UA_hx = 6500.0;             % Overall heat transfer coeff * area [W/K]

%% 3. Pump, Fan & PUE Power Model
P.P_pump0 = 450.0;            % Pump electrical power at m_dot0 [W]
P.P_aux   = 350.0;            % CDU controls, valves, sensors [W]
P.k_fan   = 0.018;            % Dry cooler fan power fraction of rejected heat [W/W]

%% 4. Controller & Safety Limits
P.T_b_sp     = 40.0;          % Target dielectric bath setpoint [degC]
P.T_j_limit  = 75.0;          % Soft thermal warning limit for CPU/GPU die [degC]
P.T_j_trip   = 82.0;          % Hard safety interlock trip for die [degC]
P.T_b_trip   = 52.0;          % Hard safety interlock trip for bath [degC]

P.m_dot_min  = 0.20;          % Minimum circulation flow [kg/s]
P.m_dot_max  = 2.50;          % Maximum CDU pump flow [kg/s]
P.m_dot_fixed = 1.65;         % Constant baseline flow rate [kg/s]

% Baseline PID gains (tuned for EC-100 bath temperature regulation)
P.Kp = 0.28;                  % Proportional gain [kg/(s*K)]
P.Ki = 0.0018;                % Integral gain [kg/(s^2*K)]
P.Kd = 8.5;                   % Derivative gain [kg/K]
P.N_filt = 0.05;              % Derivative low-pass filter cutoff [rad/s]
P.Kb_aw  = 0.05;              % Anti-windup back-calculation gain

% ML Layer Feedforward & Gain Scheduling Parameters
P.dT_target_ff = 12.0;        % Target CDU delta-T for feedforward sizing [K]
P.ml_gain_sched = 0.35;       % Adaptive gain scaling factor for predicted bursts

end
