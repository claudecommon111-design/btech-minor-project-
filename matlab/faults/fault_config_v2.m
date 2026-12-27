function c = fault_config_v2()
%FAULT_CONFIG_V2 Fault ranges of dataset v2. Each pair is [low, high], uniform.
%   Must equal V2 in python/pvfd/datagen/generate_dataset.py; the tests check this.
c.classes = {'normal', 'shading', 'loose_connection', 'degradation', 'sensor_fault'};
c.weather = {'clear', 'cloudy', 'ramp', 'afternoon', 'overcast'};
c.sensor_modes = {'G_frozen', 'G_gain', 'T_offset', 'I_spikes'};
c.runs_per_class = 160;
c.minutes = 120;
c.system_factor = [0.95, 1.03];     % soiling, mismatch, tracking losses
c.shading_k = [0.1, 0.8];           % share of light lost by the shaded cells
c.shading_drift = [-0.1, 0.1];      % change of k over the run
c.shading_edge = [3, 10];           % minutes for a shadow to move in
c.contact_r = [0.01, 0.08];         % contact resistance / (Vmp/Imp)
c.dip_prob = [0.03, 0.15];          % share of minutes with an open contact
c.dip_factor = [0.2, 0.7];          % current left during a dip
c.degradation_i = [0.03, 0.20];     % current loss
c.degradation_v = [0.01, 0.04];     % voltage loss
c.gain_low = [0.55, 0.85];          % irradiance sensor reads low
c.gain_high = [1.15, 1.6];          % irradiance sensor reads high
c.t_offset = [10, 30];              % degC, either sign
c.spike_prob = [0.03, 0.15];
c.spike_gain = [1.3, 3.0];
c.onset_fraction = 0.5;             % share of runs whose fault starts mid-run
c.onset_minute = [20, 90];          % shading, loose connection, sensor fault only
c.noise = 0.01;                     % V, I and G sensor noise (1 sigma, relative)
c.noise_t = 0.3;                    % temperature noise (1 sigma) [degC]
end
