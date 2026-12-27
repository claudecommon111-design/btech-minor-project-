function d = draw_run(label, cfg)
%DRAW_RUN Pick all random quantities of one two-hour run.
%   Keeping every random number here makes SIMULATE_RUN deterministic: the same d
%   always gives the same run, which is how the tests replay real dataset runs.
n = cfg.minutes;
d.label = label;
d.weather = pick(cfg.weather);
d.g_true = irradiance_profile(n, d.weather);                       % [W/m^2]
d.ta_true = uniform([18, 42]) + linspace(0, uniform([-2, 2]), n)' + 0.2 * randn(n, 1);  % [degC]
d.system_factor = uniform(cfg.system_factor);
d.onset = 0;                                                       % minute the fault starts
if any(strcmp(label, {'shading', 'loose_connection', 'sensor_fault'})) && rand < cfg.onset_fraction
    d.onset = randi(cfg.onset_minute);
end
d.noise_v = cfg.noise * randn(n, 1);
d.noise_i = cfg.noise * randn(n, 1);
d.noise_g = cfg.noise * randn(n, 1);
d.noise_ta = cfg.noise_t * randn(n, 1);

switch label
    case 'normal'
    case 'shading'
        d.k0 = uniform(cfg.shading_k);
        d.k_drift = uniform(cfg.shading_drift);
        d.edge_minutes = randi(cfg.shading_edge);
    case 'loose_connection'
        d.r_fraction = uniform(cfg.contact_r);
        d.dips = rand(n, 1) < uniform(cfg.dip_prob);
        d.dip_factor = uniform(cfg.dip_factor, n);
    case 'degradation'
        d.loss_i = uniform(cfg.degradation_i);
        d.loss_v = uniform(cfg.degradation_v);
    case 'sensor_fault'
        d.mode = pick(cfg.sensor_modes);
        d.stuck_minute = randi([0, 9]);          % used when frozen from the start
        if rand < 0.5
            d.gain = uniform(cfg.gain_low);
        else
            d.gain = uniform(cfg.gain_high);
        end
        d.offset = pick({-1, 1}) * uniform(cfg.t_offset);
        d.spikes = rand(n, 1) < uniform(cfg.spike_prob);
        d.spike_gain = uniform(cfg.spike_gain, n);
    otherwise
        error('pv:label', 'Unknown class "%s"', label);
end
end

function x = uniform(range, n)
if nargin < 2
    n = 1;
end
x = range(1) + (range(2) - range(1)) * rand(n, 1);
end

function x = pick(list)
x = list{randi(numel(list))};
end
