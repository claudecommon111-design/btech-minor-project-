function run_matlab_tests(referenceFile)
%RUN_MATLAB_TESTS Check the MATLAB panel and fault models. Run from anywhere:
%   run_matlab_tests
%   Stops with an error at the first failed check. Needs base MATLAB only.
here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));
for folder = {'pv', 'faults', 'simulation'}
    addpath(fullfile(root, 'matlab', folder{1}));
end
if nargin < 1
    referenceFile = fullfile(here, 'reference', 'dataset_v2_runs.json');
end

s = pv_extract_parameters(pv_load_module());
m = s.module;

% --- 1. Healthy panel ---------------------------------------------------
fit = jsondecode(fileread(fullfile(root, 'reports', 'metrics', 'stage2_fitted_parameters.json')));
err = abs([s.i_ph_ref / fit.i_ph_ref, s.i_0_ref / fit.i_0_ref, s.r_s / fit.r_s, s.r_sh / fit.r_sh] - 1);
check('fitted parameters equal the Python model', max(err), 1e-6);

p = pv_operating_params(s, 1000, 25);
[vmp, imp, voc] = pv_mpp(p);
check('STC gives the datasheet Vmp, Imp, Voc, Isc', ...
    max(abs([vmp / m.v_mp, imp / m.i_mp, voc / m.v_oc, pv_current(0, p) / m.i_sc] - 1)), 1e-6);

ref = csvread(fullfile(root, 'reports', 'metrics', 'stage2_pv_characteristics.csv'), 1, 0);
worst = 0;
for k = 1:size(ref, 1)
    p = pv_operating_params(s, ref(k, 1), ref(k, 2));
    [vmp, imp, voc] = pv_mpp(p);
    worst = max([worst, abs([pv_current(0, p), voc, vmp, imp, vmp * imp] - ref(k, 3:7))]);
    v = linspace(0, voc, 5000);
    assert(vmp * imp >= max(v .* pv_current(v, p)) - 1e-9, 'MPP is not the highest point of the P-V curve');
end
check('15 (G, T) points equal the Python table', worst, 1.1e-5);

% --- 2. Panel circuit with faults ----------------------------------------
p = pv_operating_params(s, 800, 45);
[vmp, imp] = pv_mpp(p);
[v, i] = fault_iv_curve(s, 800, 45, 'normal', 0, 5000);
check('healthy circuit lies on the single-diode curve', max(abs(i - pv_current(v, p))), 1e-9);
[v, i] = fault_iv_curve(s, 800, 45, 'shading', 0.6, 5000);
P = v .* i;
nPeaks = sum(P(2:end-1) > P(1:end-2) & P(2:end-1) > P(3:end));
assert(nPeaks == 2, 'shading should give two power peaks, found %d', nPeaks);
fprintf('  ok    shading gives two power peaks\n');
[v, i] = fault_iv_curve(s, 800, 45, 'loose_connection', 1.0, 5000);
check('contact resistance lowers V by I*R', max(abs(v + i * 1.0 - pv_junction_side(i, p))), 1e-6);
[v, i] = fault_iv_curve(s, 800, 45, 'degradation', [0.1, 0.02], 5000);
assert(max(v .* i) < 0.92 * vmp * imp, 'degradation should cost at least the current loss');

% --- 3. Fault equations: replay real dataset runs ------------------------
r = jsondecode(fileread(referenceFile));
cfg = fault_config_v2();
c = r.config;
pairs = {cfg.runs_per_class, c.episodes_per_class; cfg.shading_k, c.shading_k; ...
    cfg.contact_r, c.contact_r; cfg.dip_prob, c.dip_prob; cfg.degradation_i, c.degradation_i; ...
    cfg.gain_low, c.gain_low; cfg.gain_high, c.gain_high; cfg.t_offset, c.t_offset; ...
    cfg.spike_prob, c.spike_prob; cfg.spike_gain, c.spike_gain; cfg.onset_fraction, c.onset_fraction; ...
    cfg.onset_minute + [0, 1], c.onset_minute; cfg.shading_edge + [0, 1], c.shading_edge};
for k = 1:size(pairs, 1)
    assert(isequal(pairs{k, 1}(:), pairs{k, 2}(:)), 'fault range %d differs from Python', k);
end
fprintf('  ok    fault ranges equal the Python dataset v2 settings\n');

table = pv_mpp_table(s);
names = fieldnames(r.runs(1).expected);
worst = zeros(1, numel(names));
for k = 1:numel(r.runs)
    d = r.runs(k);
    if iscell(d), d = d{1}; end
    out = simulate_run(d.draws, table);
    for q = 1:numel(names)
        worst(q) = max(worst(q), max(abs(out.(names{q}) - d.expected.(names{q}))));
    end
end
for q = 1:numel(names)
    check(sprintf('%d replayed runs: %s', numel(r.runs), names{q}), worst(q), 1e-5);
end

% --- 4. New random runs ---------------------------------------------------
data = simulate_dataset(table, cfg, 4, 1);
again = simulate_dataset(table, cfg, 4, 1);
assert(isequal(data, again), 'same seed must give the same runs');
assert(numel(data.voltage) == 4 * 5 * 120 && all(isfinite(data.power_ratio)), 'bad dataset');
assert(isequal(unique(data.fault_class)', 0:4), 'a class is missing');
fprintf('  ok    new random runs are complete and repeatable\n');
fprintf('RESULT: PASS\n');
end

function v = pv_junction_side(i, p)
% Terminal voltage of the healthy panel at current i, by inverting pv_current.
v = zeros(size(i));
for k = 1:numel(i)
    v(k) = fzero(@(x) pv_current(max(x, 0), p) - i(k) - min(x, 0), [0, 25]);
end
end

function check(what, value, limit)
assert(value <= limit, 'FAIL  %s: error %.3g is above %.3g', what, value, limit);
fprintf('  ok    %s (max error %.1e)\n', what, value);
end
