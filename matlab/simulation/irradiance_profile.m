function g = irradiance_profile(n, kind)
%IRRADIANCE_PROFILE True irradiance of one run [W/m^2], one value per minute.
%   kind: 'clear', 'cloudy', 'ramp', 'afternoon' or 'overcast'
%   Same equations as python/pvfd/datagen/scenarios.py.
t = linspace(0, 1, n)';
peak = uniform(450, 1050);
switch kind
    case 'clear'
        g = peak * (0.85 + 0.15 * sin(pi * t));
    case 'cloudy'                                % clouds cut 30-70 %, 5-minute edges
        dark = rand(n, 1) < 0.08;
        g = peak * (1 - uniform(0.3, 0.7) * dark);
        g = filter(ones(5, 1) / 5, 1, [g(1) * ones(4, 1); g]);
        g = g(5:end);
    case 'ramp'
        g = linspace(uniform(200, 500), peak, n)';
    case 'afternoon'
        g = linspace(peak, uniform(200, 500), n)';
    case 'overcast'
        swing = 0.2 * sin(2 * pi * (uniform(1, 3) * t + rand));
        g = uniform(180, 400) * (1 + swing);
    otherwise
        error('pv:weather', 'Unknown weather type "%s"', kind);
end
g = min(max(g + 8 * randn(n, 1), 50), 1200);
end

function x = uniform(lo, hi)
x = lo + (hi - lo) * rand;
end
