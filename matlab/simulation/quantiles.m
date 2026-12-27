function q = quantiles(x, probs)
%QUANTILES Quantiles by linear interpolation (no Statistics Toolbox needed).
x = sort(x(:));
q = interp1(linspace(0, 1, numel(x)), x, probs);
end
