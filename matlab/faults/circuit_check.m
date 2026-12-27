function rows = circuit_check(s, G, Tc)
%CIRCUIT_CHECK Compare the dataset's fault equations with the panel circuit.
%   For each fault strength, the circuit's own maximum power point (from
%   FAULT_IV_CURVE) is compared with the point given by PANEL_FAULT.
%   rows: struct array with fault, strength, and V/Vmp, I/Imp of both.
p = pv_operating_params(s, G, Tc);
[vmp, imp, voc] = pv_mpp(p);
rRef = s.module.v_mp / s.module.i_mp;
rows = struct('fault', {}, 'strength', {}, 'v_circuit', {}, 'i_circuit', {}, 'v_dataset', {}, 'i_dataset', {});
for k = 0.1:0.05:0.8
    add('shading', k, k, 1, 0, 1, 0, 0);
end
for f = [0.01, 0.04, 0.08]
    add('loose_connection', f, f * rRef, 2, f * rRef, 1, 0, 0);
end
for d = [0.03, 0.10, 0.20; 0.01, 0.02, 0.04]
    add('degradation', d(1), d', 3, 0, 1, d(1), d(2));
end
% Contact partly open: the panel still sits on its healthy I-V curve, at less current.
for left = [0.7, 0.45, 0.2]
    vCurve = fzero(@(x) pv_current(x, p) - left * imp, [vmp, voc]);
    [v, i] = panel_fault(vmp, imp, voc, 2, 1, 0, 0, left, 0, 0);
    rows(end + 1) = make_row('open_contact', left, vCurve, left * imp, v, i);
end

    function add(name, strength, circuitArg, id, r, dip, lossI, lossV)
        [vc, ic] = fault_iv_curve(s, G, Tc, name, circuitArg, 20000);
        [~, q] = max(vc .* ic);
        [v, i] = panel_fault(vmp, imp, voc, id, 1, strength, r, dip, lossI, lossV);
        rows(end + 1) = make_row(name, strength, vc(q), ic(q), v, i);
    end

    function row = make_row(name, strength, vc, ic, v, i)
        row = struct('fault', name, 'strength', strength, 'v_circuit', vc / vmp, ...
            'i_circuit', ic / imp, 'v_dataset', v / vmp, 'i_dataset', i / imp);
    end
end
