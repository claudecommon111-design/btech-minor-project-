function d = read_dataset(file)
%READ_DATASET Read a fault dataset CSV into a struct of column vectors.
fid = fopen(file, 'r');
if fid < 0
    error('pv:file', 'Cannot open %s', file);
end
c = textscan(fid, '%f %s %f %f %f %f %f %f %f %f %f %f %s %s', 'Delimiter', ',', 'HeaderLines', 1);
fclose(fid);
names = {'episode', 'timestamp', 'voltage', 'current', 'power', 'irradiance', 'temperature', ...
    'expected_voltage', 'expected_current', 'expected_power', 'power_ratio', 'fault_class'};
for k = [1, 3:12]
    d.(names{k}) = c{k};
end
end
