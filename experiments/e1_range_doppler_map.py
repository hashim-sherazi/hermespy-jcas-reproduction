"""E1: range-Doppler map of three targets and the resolution limits of the wideband frame.

Two targets sit exactly one range cell apart (c / 2B) at the same speed; the
periodogram should still separate them. A third target sits far away and moves
the other way.
"""

import json

import numpy as np

from common import RESULTS, plt
from jcas import WIDEBAND_24GHZ, Target, qpsk_symbols, radar_receive, divide, range_doppler_map

p = WIDEBAND_24GHZ
rng = np.random.default_rng(1)
targets = [
    Target(50.0, 10.0),
    Target(50.0 + p.range_resolution, 10.0),
    Target(120.0, -30.0, amplitude=0.5),
]
tx, _ = qpsk_symbols(p, rng)
rx = radar_receive(p, tx, targets, snr_db=-20, rng=rng)
power, ranges, velocities = range_doppler_map(p, divide(rx, tx), oversampling=4)

db = 10 * np.log10(power + 1e-12)
r_sel = ranges <= 150
fig, ax = plt.subplots(figsize=(7, 4.2))
im = ax.imshow(db[r_sel].T, origin="lower", aspect="auto", vmin=-40, vmax=0, cmap="viridis",
               extent=[ranges[r_sel][0], ranges[r_sel][-1], velocities[0], velocities[-1]])
ax.set_ylim(-60, 60)
ax.set_xlabel("Range (m)")
ax.set_ylabel("Radial speed (m/s)")
ax.set_title("Range-Doppler map: 24 GHz, N=1024, M=256, SNR -20 dB per element", fontsize=10)
for t in targets:
    ax.plot(t.range, t.velocity, "r+", ms=10, mew=1.2)
fig.colorbar(im, label="Power (dB, normalised)")
fig.tight_layout()
fig.savefig(RESULTS / "e1_range_doppler_map.png")

# Zoomed range cut through the two close targets, on a finer grid (16x zero-padding).
power, ranges, velocities = range_doppler_map(p, divide(rx, tx), oversampling=16)
db = 10 * np.log10(power + 1e-12)
v_idx = np.argmin(np.abs(velocities - 10.0))
zoom = (ranges > 45) & (ranges < 57)
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(ranges[zoom], db[zoom, v_idx], lw=1.4)
for t in targets[:2]:
    ax.axvline(t.range, color="r", ls="--", lw=0.8)
ax.set_xlabel("Range (m)")
ax.set_ylabel("Power (dB)")
ax.set_title(f"Range cut at 10 m/s: two targets {p.range_resolution:.2f} m apart (one cell) are resolved", fontsize=10)
fig.tight_layout()
fig.savefig(RESULTS / "e1_range_cut.png")

with open(RESULTS / "e1_parameters.json", "w") as f:
    json.dump({k: round(v, 3) for k, v in p.summary().items()}, f, indent=2)
print(json.dumps({k: round(v, 3) for k, v in p.summary().items()}, indent=2))
