% Hypothetical thermal step response, not measured.
t=0:600; R=[0.045;0.055]; C=1200; q=700; Tf=35;
T=Tf+q.*R.*(1-exp(-t./(C.*R)));
plot(t,T); xlabel('Time (s)'); ylabel('Junction temperature (C)'); legend('0.045 K/W','0.055 K/W'); grid on;
exportgraphics(gcf,'transient_matlab.pdf','ContentType','vector');
