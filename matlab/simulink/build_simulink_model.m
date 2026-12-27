function maxError = build_simulink_model(label, seed)
%BUILD_SIMULINK_MODEL Build pv_fault_model.slx, run it and check it.
%   build_simulink_model                   a shading run
%   build_simulink_model('degradation')    another class
%   build_simulink_model('shading', 7)     another random run
%   Classes: normal, shading, loose_connection, degradation, sensor_fault
%
%   The model is created by code, so it is saved in YOUR Simulink release.
%   Only standard Simulink blocks are used. One second of model time is one minute.
%   After running, the result is compared with SIMULATE_RUN (the pure MATLAB version).
if nargin < 1, label = 'shading'; end
if nargin < 2, seed = 1; end
MODEL = 'pv_fault_model';
here = fileparts(mfilename('fullpath'));
matlabDir = fileparts(here);
for folder = {'pv', 'faults', 'simulation'}
    addpath(fullfile(matlabDir, folder{1}));
end

% --- Input data, placed in the base workspace so that the Run button works too
cfg = fault_config_v2();
table = pv_mpp_table(pv_extract_parameters(pv_load_module()));
rng(seed);
d = draw_run(label, cfg);
u = run_signals(d, table);
signals = {'g_true', 'ta_true', 'active', 'k', 'dip', 'noise_v', 'noise_i', 'noise_g', ...
    'noise_ta', 'g_gain', 'g_frozen', 'g_stuck', 'ta_offset', 'spike'};
simIn = (0:cfg.minutes - 1)';
for s = 1:numel(signals)
    simIn = [simIn, u.(signals{s})]; %#ok<AGROW>
end
assignin('base', 'simIn', simIn);
assignin('base', 'runIn', u);
assignin('base', 'pv', table);

% --- Model
if bdIsLoaded(MODEL), close_system(MODEL, 0); end
new_system(MODEL);
open_system(MODEL);
set_param(MODEL, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', 'StopTime', num2str(cfg.minutes - 1));

block('Run inputs', 'simulink/Sources/From Workspace', 'VariableName', 'simIn', ...
    'SampleTime', '1', 'Interpolate', 'off', 'OutputAfterFinalValue', 'Holding final value');
block('Signals', 'simulink/Signal Routing/Demux', 'Outputs', num2str(numel(signals)));
wire('Run inputs/1', 'Signals/1');

% Healthy panel: cell temperature, then the MPP table
operating_point('true', from('g_true'), from('ta_true'), {'vmp', 'imp', 'voc'});
block('System factor', 'simulink/Math Operations/Gain', 'Gain', 'runIn.system_factor');
wire('true imp/1', 'System factor/1');

% Panel with fault
constants = {'class_id', 'contact_r', 'loss_i', 'loss_v'};
for s = 1:numel(constants)
    block(constants{s}, 'simulink/Sources/Constant', 'Value', ['runIn.' constants{s}], 'SampleTime', '1');
end
function_block('Panel fault', fullfile(matlabDir, 'faults', 'panel_fault.m'));
wire_all('Panel fault', {'true vmp/1', 'System factor/1', 'true voc/1', 'class_id/1', ...
    from('active'), from('k'), 'contact_r/1', from('dip'), 'loss_i/1', 'loss_v/1'});

% Sensors
function_block('Sensors', fullfile(matlabDir, 'faults', 'sensor_readings.m'));
wire_all('Sensors', {'Panel fault/1', 'Panel fault/2', from('g_true'), from('ta_true'), ...
    from('noise_v'), from('noise_i'), from('noise_g'), from('noise_ta'), from('g_gain'), ...
    from('g_frozen'), from('g_stuck'), from('ta_offset'), from('spike')});

% Expected power from the sensor readings, and the power ratio
operating_point('expected', 'Sensors/3', 'Sensors/4', {'vmp', 'imp'});
block('Power', 'simulink/Math Operations/Product', 'Inputs', '**');
wire_all('Power', {'Sensors/1', 'Sensors/2'});
block('Expected power', 'simulink/Math Operations/Product', 'Inputs', '**');
wire_all('Expected power', {'expected vmp/1', 'expected imp/1'});
block('Power ratio', 'simulink/Math Operations/Product', 'Inputs', '*/');
wire_all('Power ratio', {'Power/1', 'Expected power/1'});

% Displays and output
block('Power scope', 'simulink/Sinks/Scope', 'NumInputPorts', '2');
wire_all('Power scope', {'Power/1', 'Expected power/1'});
block('Ratio scope', 'simulink/Sinks/Scope');
wire('Power ratio/1', 'Ratio scope/1');
outputs = {'voltage', 'current', 'irradiance', 'temperature', 'power', 'expected_power', 'power_ratio'};
block('All outputs', 'simulink/Signal Routing/Mux', 'Inputs', num2str(numel(outputs)));
wire_all('All outputs', {'Sensors/1', 'Sensors/2', 'Sensors/3', 'Sensors/4', 'Power/1', ...
    'Expected power/1', 'Power ratio/1'});
block('To workspace', 'simulink/Sinks/To Workspace', 'VariableName', 'simOut', 'SaveFormat', 'Array');
wire('All outputs/1', 'To workspace/1');

Simulink.BlockDiagram.arrangeSystem(MODEL);
save_system(MODEL, fullfile(here, [MODEL '.slx']));

% --- Run and compare with the pure MATLAB version
result = sim(MODEL, 'ReturnWorkspaceOutputs', 'on');
y = result.get('simOut');
r = simulate_run(d, table);
maxError = 0;
for s = 1:numel(outputs)
    maxError = max(maxError, max(abs(y(:, s) - r.(outputs{s}))));
end
fprintf('%s run: largest difference between Simulink and MATLAB = %.2g\n', label, maxError);
if maxError < 1e-6
    fprintf('RESULT: PASS\n');
else
    fprintf('RESULT: FAIL\n');
end

    function block(name, library, varargin)
        add_block(library, [MODEL '/' name], varargin{:});
    end

    function wire(source, target)
        add_line(MODEL, source, target, 'autorouting', 'on');
    end

    function wire_all(target, sources)
        for p = 1:numel(sources)
            wire(sources{p}, sprintf('%s/%d', target, p));
        end
    end

    function port = from(signal)
        port = sprintf('Signals/%d', find(strcmp(signal, signals)));
    end

    function operating_point(prefix, gPort, taPort, quantities)
        % Tc = Ta + (NOCT - 20)/800 * G, then one table per quantity
        block([prefix ' heating'], 'simulink/Math Operations/Gain', 'Gain', '(pv.noct - 20)/800');
        block([prefix ' Tc'], 'simulink/Math Operations/Add', 'Inputs', '++');
        wire(gPort, [prefix ' heating/1']);
        wire(taPort, [prefix ' Tc/1']);
        wire([prefix ' heating/1'], [prefix ' Tc/2']);
        for q = 1:numel(quantities)
            name = [prefix ' ' quantities{q}];
            block(name, 'simulink/Lookup Tables/2-D Lookup Table', 'Table', ['pv.' quantities{q}], ...
                'BreakpointsForDimension1', 'pv.g', 'BreakpointsForDimension2', 'pv.tc', ...
                'ExtrapMethod', 'Linear');
            wire(gPort, [name '/1']);
            wire([prefix ' Tc/1'], [name '/2']);
        end
    end

    function function_block(name, file)
        % MATLAB Function block whose code is an existing .m file
        block(name, 'simulink/User-Defined Functions/MATLAB Function');
        root = sfroot;
        chart = root.find('-isa', 'Stateflow.EMChart', 'Path', [MODEL '/' name]);
        chart.Script = fileread(file);
    end
end
