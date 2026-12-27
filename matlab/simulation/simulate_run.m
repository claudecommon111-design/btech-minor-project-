function r = simulate_run(d, table)
%SIMULATE_RUN Simulate one run (one sample per minute) of the panel and its sensors.
%   d      random quantities from DRAW_RUN
%   table  healthy operating points from PV_MPP_TABLE
%   r      column vectors: voltage, current, power, irradiance, temperature,
%          expected_voltage, expected_current, expected_power, power_ratio,
%          fault_class (0-4, per minute)
%
%   weather -> healthy MPP -> PANEL_FAULT -> SENSOR_READINGS -> expected power
%   Same model as dataset v2 (python/pvfd/datagen/generate_dataset.py).
u = run_signals(d, table);
n = numel(u.g_true);

% Healthy panel at its maximum power point
[vmp, imp, voc] = pv_mpp_lookup(table, u.g_true, u.ta_true);
imp = imp * u.system_factor;

r.voltage = zeros(n, 1);
r.current = zeros(n, 1);
r.power = zeros(n, 1);
r.irradiance = zeros(n, 1);
r.temperature = zeros(n, 1);
for t = 1:n
    [v, i] = panel_fault(vmp(t), imp(t), voc(t), u.class_id, u.active(t), u.k(t), ...
        u.contact_r, u.dip(t), u.loss_i, u.loss_v);
    [r.voltage(t), r.current(t), r.irradiance(t), r.temperature(t)] = sensor_readings( ...
        v, i, u.g_true(t), u.ta_true(t), u.noise_v(t), u.noise_i(t), u.noise_g(t), u.noise_ta(t), ...
        u.g_gain(t), u.g_frozen(t), u.g_stuck(t), u.ta_offset(t), u.spike(t));
end
r.power = r.voltage .* r.current;

% Expected power, from the SENSOR readings only (as a real monitor would have to do)
[r.expected_voltage, r.expected_current] = pv_mpp_lookup(table, r.irradiance, r.temperature);
r.expected_power = r.expected_voltage .* r.expected_current;
r.power_ratio = r.power ./ max(r.expected_power, 1e-6);
r.fault_class = u.class_id * u.active;
end
