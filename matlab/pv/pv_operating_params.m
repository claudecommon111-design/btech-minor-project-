function p = pv_operating_params(s, G, Tc)
%PV_OPERATING_PARAMS Correct the STC parameters for irradiance and temperature.
%   p = PV_OPERATING_PARAMS(s, G, Tc)   G [W/m^2], Tc = CELL temperature [degC]
%   Fields of p: i_ph [A], i_0 [A], a [V], r_s [ohm], r_sh [ohm]
%
%   Iph = (Iph_ref + Ki*dT) * G/1000        photocurrent follows the light
%   I0  = I0_ref * f(T)/f(25 degC), with f chosen so that Voc follows Kv
%   Rs and Rsh are held constant (assumption).
if ~isfinite(G) || G < 0
    error('pv:irradiance', 'Irradiance must be >= 0 W/m^2, got %g', G);
end
if ~(Tc >= -40 && Tc <= 100)
    error('pv:temperature', 'Cell temperature %g degC is outside -40..100', Tc);
end
Q = 1.602176634e-19;  K = 1.380649e-23;
m = s.module;
dT = Tc - 25;
a = @(tc) s.n * m.n_cells * K * (tc + 273.15) / Q;
f = @(d) (m.i_sc + m.k_i * d) / expm1((m.v_oc + m.k_v * d) / a(25 + d));
p.i_ph = (s.i_ph_ref + m.k_i * dT) * G / 1000;
p.i_0 = s.i_0_ref * f(dT) / f(0);
p.a = a(Tc);
p.r_s = s.r_s;
p.r_sh = s.r_sh;
end
