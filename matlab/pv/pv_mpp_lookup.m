function [vmp, imp, voc] = pv_mpp_lookup(t, G, Ta)
%PV_MPP_LOOKUP Healthy operating point for irradiance G and AMBIENT temperature Ta.
%   Cell temperature (NOCT model): Tc = Ta + (NOCT - 20)/800 * G
%   Bilinear interpolation in the table, extended linearly beyond its edges
%   (an irradiance sensor that reads high can go above 1250 W/m^2).
Tc = Ta + (t.noct - 20) / 800 * G;
[ig, wg] = cell_index(G, t.g);
[it, wt] = cell_index(Tc, t.tc);
vmp = bilinear(t.vmp, ig, wg, it, wt);
imp = bilinear(t.imp, ig, wg, it, wt);
voc = bilinear(t.voc, ig, wg, it, wt);
end

function [k, w] = cell_index(x, grid)
h = grid(2) - grid(1);
k = min(max(floor((x - grid(1)) / h) + 1, 1), numel(grid) - 1);
w = (x - reshape(grid(k), size(x))) / h;
end

function z = bilinear(tab, i, wi, j, wj)
n = size(tab, 1);
at = @(a, b) reshape(tab(a + (b - 1) * n), size(i));
z = (1 - wi) .* (1 - wj) .* at(i, j) + wi .* (1 - wj) .* at(i + 1, j) + ...
    (1 - wi) .* wj .* at(i, j + 1) + wi .* wj .* at(i + 1, j + 1);
z = max(z, 0);
end
