function check_env()
%CHECK_ENV Milestone 1 check of MATLAB, toolboxes and the shared config.
%   Run from the repository root:  addpath('matlab'); check_env
%   Required: MATLAB, Simulink. Optional: Simscape, Simscape Electrical,
%   Deep Learning Toolbox (fallbacks are described in the plan, Section 8).

fprintf('MATLAB %s on %s\n', version, computer);

products = { ...
    'Simulink',               'Simulink',            true;
    'Simscape',               'Simscape',            false;
    'Simscape Electrical',    'Power_System_Blocks', false;
    'Deep Learning Toolbox',  'Neural_Network_Toolbox', false};

installed = ver;
names = {installed.Name};
allOk = true;
for k = 1:size(products, 1)
    name = products{k, 1};
    feature = products{k, 2};
    required = products{k, 3};
    isInstalled = any(strcmp(names, name));
    hasLicence = isInstalled && license('test', feature);
    if hasLicence
        status = 'ok   ';
    elseif required
        status = 'FAIL ';
        allOk = false;
    else
        status = 'skip ';
    end
    fprintf('  %s %-24s installed=%d licence=%d%s\n', status, name, ...
        isInstalled, hasLicence, ternary(required, '  (required)', '  (optional)'));
end

cfgFile = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'config', 'pv_params.json');
try
    cfg = jsondecode(fileread(cfgFile));
    m = cfg.modules.(cfg.active_module);
    fprintf('Config: active module %s, Pmax %.1f W, Voc %.2f V, Isc %.2f A\n', ...
        cfg.active_module, m.p_max_w, m.v_oc_v, m.i_sc_a);
catch err
    fprintf('  FAIL config: %s\n', err.message);
    allOk = false;
end

if allOk
    fprintf('RESULT: PASS\n');
else
    fprintf('RESULT: FAIL\n');
end
end

function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end
