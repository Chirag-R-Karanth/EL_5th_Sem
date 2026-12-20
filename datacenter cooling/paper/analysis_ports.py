"""Python port of analysis.R and analysis_mat.m (R and MATLAB are not installed).

Produces the same artefacts the originals would:
  rack_R.pdf          -- analysis.R: matplot-style exhaust profile
  transient_matlab.pdf -- analysis_mat.m: two resistance step responses, gridded
"""
import numpy as np
import matplotlib.pyplot as plt

u = np.arange(20, 42 + 1, 2)
a = np.array([24.2, 24.7, 24.5, 23.6, 24.9, 24.2, 25.3, 32.2, 31.6, 33.1, 28.3, 28.6])
b = np.array([23.9, 24.7, 24.4, 23.9, 25.3, 24.5, 27.1, 35.1, 34.1, 34.1, 31.6, 30.1])

# ---- analysis.R: print(summary(b - a)) ----
d = b - a
q = np.quantile(d, [0.0, 0.25, 0.5, 0.75, 1.0])
print("   Min. 1st Qu.  Median    Mean 3rd Qu.    Max.")
print(" ".join(f"{v:7.4f}" for v in [q[0], q[1], q[2], d.mean(), q[3], q[4]]))

# ---- analysis.R: matplot(u, cbind(a,b), type='b') ----
fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.plot(u, a, "o-", color="black", label="Previous")
ax.plot(u, b, "s--", color="black", label="Retrofit")
ax.set_xlabel("Rack U")
ax.set_ylabel("Exhaust temperature (C)")
ax.legend(loc="upper left", frameon=True, edgecolor="black")
fig.tight_layout()
fig.savefig("rack_R.pdf")
plt.close(fig)

# ---- analysis_mat.m: hypothetical thermal step response ----
t = np.arange(0, 600 + 1)
C, qj, Tf = 1200.0, 700.0, 35.0
fig, ax = plt.subplots(figsize=(6.4, 4.8))
for R in (0.045, 0.055):
    ax.plot(t, Tf + qj * R * (1 - np.exp(-t / (C * R))), label=f"{R} K/W")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Junction temperature (C)")
ax.legend(loc="lower right")
ax.grid(True)
fig.tight_layout()
fig.savefig("transient_matlab.pdf", transparent=True)
plt.close(fig)
