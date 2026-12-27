function [v, i] = fault_iv_curve(s, G, Tc, condition, severity, nPoints)
%FAULT_IV_CURVE I-V curve of the panel CIRCUIT with a fault in it.
%   [v, i] = FAULT_IV_CURVE(s, G, Tc, condition, severity)
%   condition          severity                    circuit change
%   'normal'           (ignored)                   none
%   'shading'          k, light lost by substring  one of two 18-cell substrings gets (1-k)*G;
%                                                  each substring has a bypass diode
%   'loose_connection' R [ohm]                     extra series resistance at the terminal
%   'degradation'      [current loss, volt. loss]  Iph*(1-dI), extra series drop dV*Vmp at Imp
%   A sensor fault does not change the panel, so it has no I-V curve of its own.
%
%   The current is swept and the voltage of each series part is added up,
%   because series-connected parts share the same current.
if nargin < 6
    nPoints = 2000;
end
V_BYPASS = 0.5;                     % Schottky forward drop [V] (assumption A-07)
p = pv_operating_params(s, G, Tc);
light = [1, 1];                     % relative irradiance of the two substrings
rExtra = 0;
switch condition
    case 'normal'
    case 'shading'
        light(2) = 1 - severity;
    case 'loose_connection'
        rExtra = severity;
    case 'degradation'
        [vmp, imp] = pv_mpp(p);
        light(:) = 1 - severity(1);
        rExtra = severity(2) * vmp / imp;
    otherwise
        error('pv:condition', 'Unknown condition "%s"', condition);
end
i = linspace(0, p.i_ph * max(light), nPoints);
v = -i * rExtra;
for k = 1:2
    v = v + max(substring_voltage(i, p, light(k)), -V_BYPASS);
end
keep = v >= 0;
v = v(keep);
i = i(keep);
end

function v = substring_voltage(i, p, light)
% Half of the module: a, Rs and Rsh are halved, currents are unchanged.
% The junction voltage u solves  Iph*light - I0*(exp(u/a)-1) - u/Rsh = I  by bisection
% (the left side falls steadily with u).
a = p.a / 2;  rs = p.r_s / 2;  rsh = p.r_sh / 2;
iph = p.i_ph * light;
lo = min((iph - i) * rsh, 0);                            % exact when the diode is off
hi = a * log1p(max(iph - i, 0) / p.i_0);
for iter = 1:60
    mid = (lo + hi) / 2;
    above = iph - p.i_0 * expm1(mid / a) - mid / rsh > i;
    lo(above) = mid(above);
    hi(~above) = mid(~above);
end
v = (lo + hi) / 2 - i * rs;
end
