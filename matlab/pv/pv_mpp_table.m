function t = pv_mpp_table(s)
%PV_MPP_TABLE Pre-compute Vmp, Imp and Voc on a (G, Tc) grid.
%   Same grid as the Python generator: G = 25:25:1250 W/m^2, Tc = -10:5:95 degC.
t.g = 25:25:1250;
t.tc = -10:5:95;
t.noct = s.module.noct;
t.r_ref = s.module.v_mp / s.module.i_mp;        % Vmp/Imp at STC [ohm]
nG = numel(t.g);
nT = numel(t.tc);
t.vmp = zeros(nG, nT);
t.imp = zeros(nG, nT);
t.voc = zeros(nG, nT);
for a = 1:nG
    for b = 1:nT
        [t.vmp(a, b), t.imp(a, b), t.voc(a, b)] = ...
            pv_mpp(pv_operating_params(s, t.g(a), t.tc(b)));
    end
end
end
