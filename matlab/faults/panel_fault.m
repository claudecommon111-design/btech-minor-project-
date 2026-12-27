function [v, i] = panel_fault(vmp, imp, voc, classId, active, k, contactR, dip, lossI, lossV)
%PANEL_FAULT Operating point of the panel at one minute, with its fault.
%   vmp, imp, voc  healthy operating point [V, A, V]
%   classId        0 normal, 1 shading, 2 loose connection, 3 degradation, 4 sensor fault
%   active         1 while the fault is present
%   k              shading: share of light lost by the shaded substring
%   contactR       loose connection: contact resistance [ohm]
%   dip            loose connection: share of current left (1 = contact closed)
%   lossI, lossV   degradation: relative current and voltage loss
%   Same equations as dataset v2. Also used as the code of the Simulink block.
v = vmp;
i = imp;
if active > 0
    if classId == 1
        if (1 - k) >= 0.5           % two bypass diodes: the right-hand P-V peak is higher
            v = vmp * 1.01;
            i = imp * (1 - k);      % the shaded cells limit the string current
        else                        % the shaded half is bypassed
            v = vmp * 0.5;
            i = imp * 0.98;
        end
    elseif classId == 2
        v = vmp - imp * contactR;   % Ohm's law across the contact
        if dip < 1                  % contact partly open: less current, V rises towards Voc
            v = v + (voc - v) * (1 - dip) * 0.5;
            i = imp * dip;
        end
    elseif classId == 3
        v = vmp * (1 - lossV);
        i = imp * (1 - lossI);
    end                             % class 4: the panel itself is healthy
end
end
