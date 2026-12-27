function i = pv_current(v, p)
%PV_CURRENT Panel current [A] at terminal voltage v [V] (scalar or array).
%   Solves  I = Iph - I0*(exp((V + I*Rs)/a) - 1) - (V + I*Rs)/Rsh
%   with Newton-Raphson. f(I) is strictly decreasing and concave, so starting
%   from I = Iph (at or above the root for V >= 0) every step moves
%   down to the single root without overshooting it.
if any(~isfinite(v(:))) || any(v(:) < 0)
    error('pv:voltage', 'Voltage must be finite and >= 0 V');
end
i = p.i_ph * ones(size(v));
for iter = 1:200
    x = min((v + i * p.r_s) / p.a, 700);        % cap avoids overflow in exp
    f = p.i_ph - p.i_0 * expm1(x) - (v + i * p.r_s) / p.r_sh - i;
    df = -p.i_0 * p.r_s / p.a * exp(x) - p.r_s / p.r_sh - 1;
    step = f ./ df;
    i = i - step;
    if all(abs(step(:)) < 1e-12)
        return
    end
end
error('pv:newton', 'Newton-Raphson did not converge');
end
