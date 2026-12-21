function p = load_pv_params(moduleName)
%LOAD_PV_PARAMS Read one module from config/pv_params.json (shared with Python).
%   p = load_pv_params()            % active module
%   p = load_pv_params('cs6p_240p_x2')
repoRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
cfg = jsondecode(fileread(fullfile(repoRoot, 'config', 'pv_params.json')));
if nargin < 1 || isempty(moduleName)
    moduleName = cfg.active_module;
end
if ~isfield(cfg.modules, moduleName)
    error('load_pv_params:unknownModule', 'Module "%s" not in pv_params.json', moduleName);
end
p = cfg.modules.(moduleName);
p.name = moduleName;
end
