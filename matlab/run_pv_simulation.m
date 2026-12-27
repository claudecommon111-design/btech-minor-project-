function run_pv_simulation()
%RUN_PV_SIMULATION Simulate the PV panel and its faults, and compare with dataset v2.
%   Set the current folder to matlab/ and type:  run_pv_simulation
%   Needs base MATLAB only. Writes
%     reports/figures/matlab/*.png                   five figures
%     reports/metrics/matlab_circuit_check.csv       fault equations against the panel circuit
%     reports/metrics/matlab_dataset_comparison.csv  MATLAB runs against dataset v2
%     data/synthetic/pv_fault_dataset_matlab.csv     800 new simulated runs
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
for folder = {'pv', 'faults', 'simulation'}
    addpath(fullfile(here, folder{1}));
end
figDir = fullfile(root, 'reports', 'figures', 'matlab');
metDir = fullfile(root, 'reports', 'metrics');
if ~exist(figDir, 'dir'), mkdir(figDir); end

fprintf('1/4 Panel model\n');
s = pv_extract_parameters(pv_load_module());
fprintf('    Iph = %.4f A, I0 = %.3g A, n = %.1f (assumed), Rs = %.3f ohm, Rsh = %.0f ohm\n', ...
    s.i_ph_ref, s.i_0_ref, s.n, s.r_s, s.r_sh);
plot_healthy(s, fullfile(figDir, 'healthy_curves.png'));

fprintf('2/4 Faults in the panel circuit (800 W/m^2, 45 degC cell)\n');
plot_faults(s, fullfile(figDir, 'fault_curves.png'));
rows = circuit_check(s, 800, 45);
plot_shading_check(rows, fullfile(figDir, 'shading_check.png'));
fid = open_file(fullfile(metDir, 'matlab_circuit_check.csv'));
fprintf(fid, 'fault,strength,v_circuit,i_circuit,v_dataset,i_dataset\n');
fprintf('    %-17s %8s  %15s  %15s\n', 'fault', 'strength', 'V/Vmp circ|data', 'I/Imp circ|data');
for r = rows
    fprintf(fid, '%s,%.2f,%.4f,%.4f,%.4f,%.4f\n', r.fault, r.strength, r.v_circuit, r.i_circuit, r.v_dataset, r.i_dataset);
    fprintf('    %-17s %8.2f  %6.3f | %6.3f  %6.3f | %6.3f\n', r.fault, r.strength, ...
        r.v_circuit, r.v_dataset, r.i_circuit, r.i_dataset);
end
fclose(fid);

fprintf('3/4 Simulating 800 two-hour runs\n');
cfg = fault_config_v2();
sim = simulate_dataset(pv_mpp_table(s), cfg, cfg.runs_per_class, 2027, ...
    fullfile(root, 'data', 'synthetic', 'pv_fault_dataset_matlab.csv'));

plot_runs(sim, fullfile(figDir, 'example_runs.png'));

fprintf('4/4 Comparing with dataset v2 (5 %%, median and 95 %% point of each class)\n');
ref = read_dataset(fullfile(root, 'data', 'synthetic', 'pv_fault_dataset_v2.csv'));
compare(sim, ref, cfg, fullfile(metDir, 'matlab_dataset_comparison.csv'), fullfile(figDir, 'dataset_comparison.png'));
fprintf('Done. Figures are in %s\n', figDir);
end

% ------------------------------------------------------------------ figures

function plot_healthy(s, file)
blue = hex({'84b9f3', '519ced', '257de0', '1b64be', '0f4a96'});
orange = hex({'f9a77c', 'f47230', 'b84a14'});
fig = new_figure(1000, 720);
G = [200, 400, 600, 800, 1000];
T = [25, 35, 45];
names = cell(1, 5);
for k = 1:5
    names{k} = sprintf('%d W/m^2', G(k));
    draw_pair(s, G(k), 25, blue(k, :), 0);
end
finish_pair(names, 'Irradiance, 25 degC cell', 0);
names = cell(1, 3);
for k = 1:3
    names{k} = sprintf('%d degC', T(k));
    draw_pair(s, 1000, T(k), orange(k, :), 2);
end
finish_pair(names, 'Cell temperature, 1000 W/m^2', 2);
save_figure(fig, file);
end

function draw_pair(s, G, T, colour, offset)
p = pv_operating_params(s, G, T);
[vmp, imp, voc] = pv_mpp(p);
v = linspace(0, voc, 400);
i = max(pv_current(v, p), 0);
subplot(2, 2, offset + 1); hold on
plot(v, i, 'Color', colour, 'LineWidth', 2);
plot(vmp, imp, 'o', 'Color', colour, 'MarkerFaceColor', colour, 'MarkerSize', 6, 'HandleVisibility', 'off');
subplot(2, 2, offset + 2); hold on
plot(v, v .* i, 'Color', colour, 'LineWidth', 2);
plot(vmp, vmp * imp, 'o', 'Color', colour, 'MarkerFaceColor', colour, 'MarkerSize', 6, 'HandleVisibility', 'off');
end

function finish_pair(names, what, offset)
subplot(2, 2, offset + 1);
style_axes('Voltage (V)', 'Current (A)', ['I-V: ' what]);
axis([0, 24, 0, 1.4]);
subplot(2, 2, offset + 2);
style_axes('Voltage (V)', 'Power (W)', ['P-V: ' what]);
axis([0, 24, 0, 24]);
legend(names, 'Location', 'northwest', 'Box', 'off');
end

function plot_faults(s, file)
rRef = s.module.v_mp / s.module.i_mp;
cases = {'normal', 0, 'Normal'; 'shading', 0.6, 'Shading, half the panel loses 60 % of its light'; ...
    'loose_connection', 0.08 * rRef, 'Loose connection, 1.3 ohm'; ...
    'degradation', [0.15, 0.03], 'Degradation, -15 % current, -3 % voltage'};
colours = class_colours();
fig = new_figure(1000, 440);
for k = 1:4
    [v, i] = fault_iv_curve(s, 800, 45, cases{k, 1}, cases{k, 2});
    [~, q] = max(v .* i);
    subplot(1, 2, 1); hold on
    plot(v, i, 'Color', colours(k, :), 'LineWidth', 2);
    subplot(1, 2, 2); hold on
    plot(v, v .* i, 'Color', colours(k, :), 'LineWidth', 2);
    plot(v(q), v(q) * i(q), 'o', 'Color', colours(k, :), 'MarkerFaceColor', colours(k, :), ...
        'MarkerSize', 7, 'HandleVisibility', 'off');
end
subplot(1, 2, 1);
style_axes('Voltage (V)', 'Current (A)', 'I-V, 800 W/m^2, 45 degC cell');
axis([0, 22, 0, 1.2]);
subplot(1, 2, 2);
style_axes('Voltage (V)', 'Power (W)', 'P-V, dots mark the maximum');
axis([0, 22, 0, 24]);
legend(cases(:, 3), 'Location', 'northwest', 'Box', 'off');
save_figure(fig, file);
end

function plot_shading_check(rows, file)
rows = rows(strcmp({rows.fault}, 'shading'));
k = 100 * [rows.strength];
fields = {'v', 'i'};
titles = {'Voltage at maximum power', 'Current at maximum power'};
units = {'V / V_{mp}', 'I / I_{mp}'};
colours = class_colours();
fig = new_figure(1000, 400);
for q = 1:2
    subplot(1, 2, q); hold on
    plot(k, [rows.([fields{q} '_circuit'])], '-', 'Color', colours(1, :), 'LineWidth', 2);
    plot(k, [rows.([fields{q} '_dataset'])], 'o', 'Color', colours(2, :), ...
        'MarkerFaceColor', colours(2, :), 'MarkerSize', 6);
    style_axes('Light lost by the shaded half (%)', units{q}, titles{q});
    axis([0, 90, 0, 1.2]);
end
legend({'Panel circuit with bypass diodes', 'Equation used in the dataset'}, 'Location', 'southwest', 'Box', 'off');
save_figure(fig, file);
end

function plot_runs(sim, file)
% One run per class; where the class allows it, one whose fault starts mid-run.
names = {'Normal', 'Shading', 'Loose connection', 'Degradation', 'Sensor fault'};
colours = class_colours();
fig = new_figure(1000, 900);
for c = 0:4
    first = unique(sim.episode(sim.fault_class == c));
    for e = first'                                % prefer a run with healthy minutes first
        in = sim.episode == e;
        if any(sim.fault_class(in) ~= c), break, end
    end
    if c == 0                                     % a run that is healthy throughout
        first = setdiff(first, unique(sim.episode(sim.fault_class > 0)));
        in = sim.episode == first(1);
    end
    subplot(3, 2, c + 1); hold on
    minute = 0:sum(in) - 1;
    plot(minute, sim.expected_power(in), '-', 'Color', colours(1, :), 'LineWidth', 2);
    plot(minute, sim.power(in), '-', 'Color', colours(2, :), 'LineWidth', 1.5);
    onset = find(sim.fault_class(in) > 0, 1) - 1;
    what = names{c + 1};
    top = 1.35 * max([sim.expected_power(in); sim.power(in)]);
    if ~isempty(onset) && onset > 0
        plot([onset, onset], [0, top], '--', 'Color', [0.4, 0.4, 0.4], 'HandleVisibility', 'off');
        what = sprintf('%s, starts at minute %d', what, onset);
    end
    style_axes('Minute', 'Power (W)', what);
    axis([0, 120, 0, top]);
    if c == 0
        legend({'Expected from the sensors', 'Measured'}, 'Location', 'southwest', 'Box', 'off');
    end
end
save_figure(fig, file);
end

function compare(sim, ref, cfg, csvFile, figFile)
what = {'power_ratio', 'v_ratio', 'i_ratio'};
titles = {'P / P_{expected}', 'V / V_{expected}', 'I / I_{expected}'};
colours = class_colours();
fid = open_file(csvFile);
fprintf(fid, 'quantity,class,source,rows,p05,median,p95\n');
fig = new_figure(1100, 420);
data = {ref, sim};
source = {'dataset_v2', 'matlab'};
for w = 1:3
    subplot(1, 3, w); hold on
    for c = 0:4
        q = zeros(2, 3);
        for k = 1:2
            d = data{k};
            in = d.fault_class == c;
            switch what{w}
                case 'power_ratio', x = d.power_ratio(in);
                case 'v_ratio', x = d.voltage(in) ./ d.expected_voltage(in);
                case 'i_ratio', x = d.current(in) ./ d.expected_current(in);
            end
            q(k, :) = quantiles(x, [0.05, 0.5, 0.95]);
            fprintf(fid, '%s,%s,%s,%d,%.4f,%.4f,%.4f\n', what{w}, cfg.classes{c + 1}, source{k}, sum(in), q(k, :));
            y = 5 - c + 0.15 * (3 - 2 * k);
            plot(q(k, [1, 3]), [y, y], '-', 'Color', colours(k, :), 'LineWidth', 3);
            h(k) = plot(q(k, 2), y, 'o', 'Color', colours(k, :), 'MarkerFaceColor', colours(k, :), 'MarkerSize', 7); %#ok<AGROW>
        end
        fprintf('    %-12s %-17s v2 %.3f %.3f %.3f   MATLAB %.3f %.3f %.3f\n', what{w}, cfg.classes{c + 1}, q');
    end
    style_axes(titles{w}, '', '');
    set(gca, 'YTick', 1:5, 'YLim', [0.4, 6.2], 'XLim', [0, 2]);
    if w == 1
        set(gca, 'YTickLabel', fliplr({'Normal', 'Shading', 'Loose', 'Degradation', 'Sensor'}));
    else
        set(gca, 'YTickLabel', {});
    end
end
fclose(fid);
legend(h, {'Dataset v2 (Python)', 'New MATLAB runs'}, 'Location', 'northeast', 'Box', 'off');
save_figure(fig, figFile);
end

% ------------------------------------------------------------------ helpers

function c = class_colours()
c = hex({'257de0', 'f47230', '00b894', 'f2a600', 'ee7fac'});
end

function c = hex(list)
c = zeros(numel(list), 3);
for k = 1:numel(list)
    c(k, :) = sscanf(list{k}, '%2x')' / 255;
end
end

function fig = new_figure(w, h)
fig = figure('Color', 'w', 'Visible', 'off', 'PaperUnits', 'inches', 'PaperPosition', [0, 0, w, h] / 100);
end

function style_axes(xText, yText, titleText)
set(gca, 'FontSize', 10, 'Box', 'off', 'XGrid', 'on', 'YGrid', 'on', 'GridColor', [0.8, 0.8, 0.8]);
xlabel(xText);
ylabel(yText);
title(titleText, 'FontWeight', 'normal');
end

function save_figure(fig, file)
print(fig, file, '-dpng', '-r200');
close(fig);
end

function fid = open_file(file)
fid = fopen(file, 'w');
if fid < 0
    error('pv:file', 'Cannot write %s', file);
end
end
