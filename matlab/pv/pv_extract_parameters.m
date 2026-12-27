function s = pv_extract_parameters(m, n)
%PV_EXTRACT_PARAMETERS Single-diode parameters at STC from datasheet values.
%   s = PV_EXTRACT_PARAMETERS(m)     ideality factor n = 1.3 (assumed)
%   s = PV_EXTRACT_PARAMETERS(m, n)
%
%   Unknowns: Iph, I0, Rs, Rsh. Conditions at 1000 W/m^2, 25 degC:
%     (1) I(0)   = Isc
%     (2) I(Voc) = 0
%     (3) I(Vmp) = Imp
%     (4) dI/dV  = -Imp/Vmp at the MPP   (from dP/dV = 0)
%
%   For a GIVEN Rs, conditions (1)-(3) are linear in [Iph, I0, 1/Rsh], so they are
%   solved exactly with a 3x3 system. Only Rs is left, and fzero finds the
%   value that also satisfies (4). No toolbox is needed.
if nargin < 2
    n = 1.3;
end
Q = 1.602176634e-19;  K = 1.380649e-23;  T_REF = 298.15;
a = n * m.n_cells * K * T_REF / Q;              % modified ideality factor [V]

% Scan Rs upward and keep the first sign change with a physical solution.
rsMax = (m.v_oc - m.v_mp) / m.i_mp;             % above this the MPP junction voltage exceeds Voc
rsGrid = linspace(0, rsMax, 200);
prev = NaN;
rs = NaN;
for k = 1:numel(rsGrid)
    [e, x] = slope_error(rsGrid(k), m, a);
    if any(x <= 0)
        e = NaN;                                % negative I0 or Rsh: not physical
    end
    if k > 1 && ~isnan(prev) && ~isnan(e) && sign(e) ~= sign(prev)
        rs = fzero(@(r) slope_error(r, m, a), rsGrid([k-1, k]), optimset('TolX', 1e-15));
        break
    end
    prev = e;
end
if isnan(rs)
    error('pv:extraction', 'No physical solution for "%s" with n = %.2f', m.name, n);
end
[~, x] = slope_error(rs, m, a);
s.module = m;
s.n = n;
s.i_ph_ref = x(1);
s.i_0_ref = x(2);
s.r_s = rs;
s.r_sh = 1 / x(3);
end

function [err, x] = slope_error(rs, m, a)
% Solve (1)-(3) for x = [Iph; I0; 1/Rsh], then return the error in (4).
vj = [m.i_sc * rs; m.v_oc; m.v_mp + m.i_mp * rs];   % junction voltages at the three points
i = [m.i_sc; 0; m.i_mp];
x = [ones(3, 1), -expm1(vj / a), -vj] \ i;
g = x(2) / a * exp(vj(3) / a) + x(3);           % junction conductance at the MPP
err = -g / (1 + g * rs) + m.i_mp / m.v_mp;
end
