function u = run_signals(d, table)
%RUN_SIGNALS Turn the random draws of a run into inputs for the panel and sensor models.
%   Vectors have one value per minute; class_id, contact_r, loss_i, loss_v and
%   system_factor are constant over the run. Unused fault inputs are neutral.
n = numel(d.g_true);
minute = (0:n-1)';
classes = {'normal', 'shading', 'loose_connection', 'degradation', 'sensor_fault'};
u.class_id = find(strcmp(d.label, classes)) - 1;
if isempty(u.class_id)
    error('pv:label', 'Unknown class "%s"', d.label);
end
u.system_factor = d.system_factor;
u.contact_r = 0;
u.loss_i = 0;
u.loss_v = 0;

u.g_true = d.g_true;
u.ta_true = d.ta_true;
u.active = double(minute >= d.onset);
u.k = zeros(n, 1);
u.dip = ones(n, 1);
u.noise_v = d.noise_v;
u.noise_i = d.noise_i;
u.noise_g = d.noise_g;
u.noise_ta = d.noise_ta;
u.g_gain = ones(n, 1);
u.g_frozen = zeros(n, 1);
u.g_stuck = zeros(n, 1);
u.ta_offset = zeros(n, 1);
u.spike = ones(n, 1);
on = u.active > 0;

switch d.label
    case 'shading'
        u.k = min(max(d.k0 + linspace(0, d.k_drift, n)', 0.05), 0.95);
        if d.onset > 0                           % the shadow moves in over a few minutes
            u.k = u.k .* min(max((minute - d.onset + 1) / d.edge_minutes, 0), 1);
        end
    case 'loose_connection'
        u.contact_r = d.r_fraction * table.r_ref;
        open = logical(d.dips);
        u.dip(open) = d.dip_factor(open);
    case 'degradation'
        u.loss_i = d.loss_i;
        u.loss_v = d.loss_v;
    case 'sensor_fault'
        switch d.mode
            case 'G_frozen'
                last = d.onset;                  % index of the last good reading (minute onset-1)
                if d.onset == 0
                    last = d.stuck_minute + 1;
                end
                u.g_frozen = u.active;
                u.g_stuck(:) = d.g_true(last) * (1 + d.noise_g(last));
            case 'G_gain'
                u.g_gain(on) = d.gain;
            case 'T_offset'
                u.ta_offset(on) = d.offset;
            case 'I_spikes'
                q = logical(d.spikes) & on;
                u.spike(q) = d.spike_gain(q);
            otherwise
                error('pv:mode', 'Unknown sensor fault "%s"', d.mode);
        end
end
end
