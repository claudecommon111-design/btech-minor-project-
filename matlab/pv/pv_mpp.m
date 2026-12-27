function [vmp, imp, voc] = pv_mpp(p)
%PV_MPP Maximum power point and open-circuit voltage of a healthy panel.
%   [vmp, imp, voc] = PV_MPP(p)
%   Written in terms of the junction voltage u = V + I*Rs, both I and V are
%   explicit:  I(u) = Iph - I0*(exp(u/a) - 1) - u/Rsh,   V(u) = u - I(u)*Rs
%   so the MPP is simply the root of dP/du = V'*I + V*I'.
if p.i_ph <= 0
    vmp = 0;  imp = 0;  voc = 0;
    return
end
I = @(u) p.i_ph - p.i_0 * expm1(u / p.a) - u / p.r_sh;
dI = @(u) -p.i_0 / p.a * exp(u / p.a) - 1 / p.r_sh;
opt = optimset('TolX', 1e-13);
voc = fzero(I, [0, p.a * log1p(p.i_ph / p.i_0)], opt);   % I = 0, so u = V = Voc
dP = @(u) (1 - p.r_s * dI(u)) * I(u) + (u - p.r_s * I(u)) * dI(u);
u = fzero(dP, [0, voc], opt);
imp = I(u);
vmp = u - imp * p.r_s;
end
