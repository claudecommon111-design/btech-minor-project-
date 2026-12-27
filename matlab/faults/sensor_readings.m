function [vMeas, iMeas, gMeas, taMeas] = sensor_readings(v, i, g, ta, nv, ni, ng, nta, gGain, frozen, gStuck, taOffset, spike)
%SENSOR_READINGS What the four sensors report at one minute.
%   v, i, g, ta      true voltage, current, irradiance, ambient temperature
%   nv, ni, ng, nta  noise (relative for V, I, G; degC for Ta)
%   gGain            irradiance-sensor gain error (1 = healthy)
%   frozen, gStuck   1 while the irradiance sensor is stuck, and the value it shows
%   taOffset         temperature-sensor offset [degC] (0 = healthy)
%   spike            current-sensor spike factor (1 = no spike)
%   Also used as the code of the Simulink block.
vMeas = max(v * (1 + nv), 0);
iMeas = max(i * (1 + ni), 0) * spike;
gMeas = max(g * (1 + ng) * gGain, 0);
if frozen > 0
    gMeas = gStuck;
end
taMeas = ta + nta + taOffset;
end
