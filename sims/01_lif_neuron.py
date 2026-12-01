"""
01_lif_neuron.py

A leaky integrate-and-fire (LIF) neuron, solved step by step with the forward Euler method.

Units: time in ms, voltage in mV, current in nA, resistance in MOhm (MOhm * nA = mV)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
# ---------------- 1. Model parameters ----------------
tau_m   = 10.0    # membrane time constant (ms) = R * C
E_L     = -70.0   # resting potential (mV)
V_th    = -50.0   # spike threshold (mV)
V_reset = -75.0   # voltage right after a spike (mV)
R_m     = 10.0    # membrane resistance (MOhm)
t_ref   = 2.0     # refractory period: no firing allowed (ms)

# ---------------- 2. Simulation settings ----------------
dt = 0.1                      # time step (ms)
T  = 200.0                    # total simulated time (ms)
time = np.arange(0, T, dt)    # 0, 0.1, 0.2, ... 199.9
n_steps = len(time)

# ---------------- 3. Input: a current step ----------------
I_amp = 2.5                                   # nA  (R*I = 25 mV)
I_ext = np.zeros(n_steps)
I_ext[(time >= 50) & (time < 150)] = I_amp    # on from 50 ms to 150 ms

# ---------------- 4. State variables ----------------
V = np.zeros(n_steps)     # membrane voltage at every time step
V[0] = E_L                # start at rest
spike_times = []          # when did it spike? (ms)
spike_idx = []            # at which time step? (for plotting)
last_spike = -np.inf      # time of the most recent spike

# ---------------- 5. The simulation loop ----------------
for k in range(n_steps - 1):
    # (a) refractory period: hold the voltage at reset
    if time[k] - last_spike < t_ref:
        V[k + 1] = V_reset
        continue

    # (b) the model: how fast is V changing right now?
    dVdt = (-(V[k] - E_L) + R_m * I_ext[k]) / tau_m

    # (c) forward Euler: take one small step in that direction
    V[k + 1] = V[k] + dt * dVdt

    # (d) spike rule: threshold crossed -> record spike, reset
    if V[k + 1] >= V_th:
        spike_times.append(time[k + 1])
        spike_idx.append(k + 1)
        V[k + 1] = V_reset
        last_spike = time[k + 1]
        # ---------------- 6. Results ----------------
n_spikes = len(spike_times)
stim_duration_s = 0.100   # current was on for 100 ms = 0.1 s
print(f"Number of spikes: {n_spikes}")
print(f"Firing rate during the step: {n_spikes / stim_duration_s:.0f} Hz")
print("Spike times (ms):", np.round(spike_times, 1))

# ---------------- 7. Plot ----------------
V_plot = V.copy()
V_plot[spike_idx] = 20.0   # cosmetic: draw each spike as a tall line

fig, (ax_I, ax_V) = plt.subplots(
    2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [1, 3]}
)
ax_I.plot(time, I_ext, color="tab:orange")
ax_I.set_ylabel("I (nA)")
ax_I.set_title("Leaky integrate-and-fire neuron")

ax_V.plot(time, V_plot, color="tab:blue")
ax_V.axhline(V_th, ls="--", color="gray", label="threshold")
ax_V.set_xlabel("time (ms)")
ax_V.set_ylabel("V (mV)")
ax_V.legend(loc="upper right")
fig.tight_layout()

fig_dir = Path(__file__).resolve().parent.parent / "figures"
fig_dir.mkdir(exist_ok=True)
fig.savefig(fig_dir / "01_lif_trace.png", dpi=150)
print("Saved figure to", fig_dir / "01_lif_trace.png")
plt.show()