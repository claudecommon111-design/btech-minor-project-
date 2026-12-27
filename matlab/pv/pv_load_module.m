function m = pv_load_module(moduleName)
%PV_LOAD_MODULE Read one PV module from config/pv_params.json (shared with Python).
%   m = PV_LOAD_MODULE()              active module
%   m = PV_LOAD_MODULE('generic_20w') a named module
%   Fields: name, i_sc [A], v_oc [V], i_mp [A], v_mp [V], n_cells [-],
%           k_i [A/K], k_v [V/K], noct [degC]
repoRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
cfg = jsondecode(fileread(fullfile(repoRoot, 'config', 'pv_params.json')));
if nargin < 1 || isempty(moduleName)
    moduleName = cfg.active_module;
end
if ~isfield(cfg.modules, moduleName)
    error('pv:unknownModule', 'Module "%s" is not in pv_params.json', moduleName);
end
c = cfg.modules.(moduleName);
if isempty(c.k_isc_pct_per_k) || isempty(c.k_voc_pct_per_k) || isempty(c.noct_c)
    error('pv:incompleteModule', 'Module "%s" has no temperature data', moduleName);
end
m.name = moduleName;
m.i_sc = c.i_sc_a;
m.v_oc = c.v_oc_v;
m.i_mp = c.i_mp_a;
m.v_mp = c.v_mp_v;
m.n_cells = c.n_cells_series;
m.k_i = c.k_isc_pct_per_k / 100 * c.i_sc_a;    % datasheets give %/K
m.k_v = c.k_voc_pct_per_k / 100 * c.v_oc_v;
m.noct = c.noct_c;
end
