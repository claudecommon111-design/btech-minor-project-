function data = simulate_dataset(table, cfg, runsPerClass, seed, outFile)
%SIMULATE_DATASET Simulate runs of all five classes; optionally write a CSV.
%   The CSV has the same columns as data/synthetic/pv_fault_dataset_v2.csv.
%   Runs are new random draws, not copies of the Python runs.
rng(seed);
labels = repmat(cfg.classes, runsPerClass, 1);
labels = labels(randperm(numel(labels)));        % run number says nothing about the class
nRuns = numel(labels);
runs = cell(nRuns, 1);
for k = 1:nRuns
    r = simulate_run(draw_run(labels{k}, cfg), table);
    r.episode = (k - 1) * ones(cfg.minutes, 1);
    runs{k} = r;
end
runs = [runs{:}];
names = fieldnames(runs);
for k = 1:numel(names)
    data.(names{k}) = vertcat(runs.(names{k}));
end
if nargin >= 5 && ~isempty(outFile)
    write_csv(data, cfg, outFile);
end
end

function write_csv(d, cfg, file)
fid = fopen(file, 'w');
if fid < 0
    error('pv:file', 'Cannot write %s', file);
end
fprintf(fid, ['episode,timestamp,voltage,current,power,irradiance,temperature,', ...
    'expected_voltage,expected_current,expected_power,power_ratio,fault_class,fault_name,source\n']);
start = datenum(2026, 6, 1, 10, 0, 0);
for k = 1:numel(d.episode)
    minute = mod(k - 1, cfg.minutes);
    stamp = datestr(start + d.episode(k) + minute / 1440, 'yyyy-mm-dd HH:MM:SS');
    fprintf(fid, '%d,%s,%.3f,%.4f,%.3f,%.2f,%.2f,%.3f,%.4f,%.3f,%.4f,%d,%s,simulated\n', ...
        d.episode(k), stamp, d.voltage(k), d.current(k), d.power(k), d.irradiance(k), ...
        d.temperature(k), d.expected_voltage(k), d.expected_current(k), d.expected_power(k), ...
        d.power_ratio(k), d.fault_class(k), cfg.classes{d.fault_class(k) + 1});
end
fclose(fid);
end
