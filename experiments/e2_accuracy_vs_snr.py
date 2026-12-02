"""E2: single-target range and speed accuracy against SNR, compared with the Cramer-Rao bound.

Reproduces the qualitative findings of Braun et al. (2011): the ML estimator has an
SNR threshold below which it fails, and the 4x zero-padded grid MLE hits a
quantisation floor at high SNR. An off-grid refinement step removes that floor and
reaches the CRB.
"""

import json
import sys
import time

import numpy as np

from common import RESULTS, plt
from jcas import (WIDEBAND_24GHZ, NARROWBAND_5_9GHZ, Target, qpsk_symbols, radar_receive, divide,
                  estimate_single_target, crb_range_std, crb_velocity_std)

TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
CONFIGS = {
    WIDEBAND_24GHZ.name: (WIDEBAND_24GHZ, np.arange(-60, -14, 3.0)),
    NARROWBAND_5_9GHZ.name: (NARROWBAND_5_9GHZ, np.arange(-45, 1, 3.0)),
}


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


results = {}
for name, (p, snrs) in CONFIGS.items():
    rng = np.random.default_rng(2)
    rows = []
    t0 = time.time()
    for snr in snrs:
        err = {"grid": ([], []), "refined": ([], [])}
        for _ in range(TRIALS):
            # Random target inside the first fifth of the unambiguous range and +-v_max/2.
            target = Target(rng.uniform(0.05, 0.2) * p.max_range,
                            rng.uniform(-0.5, 0.5) * p.max_velocity)
            tx, _ = qpsk_symbols(p, rng)
            d = divide(radar_receive(p, tx, [target], snr, rng), tx)
            for key, refine in (("grid", False), ("refined", True)):
                est = estimate_single_target(p, d, oversampling=4, refine=refine)
                err[key][0].append(est.range - target.range)
                err[key][1].append(est.velocity - target.velocity)
        rows.append({
            "snr_db": float(snr),
            "grid_range_rmse": rmse(err["grid"][0]), "grid_velocity_rmse": rmse(err["grid"][1]),
            "refined_range_rmse": rmse(err["refined"][0]),
            "refined_velocity_rmse": rmse(err["refined"][1]),
            "crb_range": crb_range_std(p, snr), "crb_velocity": crb_velocity_std(p, snr),
        })
        print(f"{name} SNR {snr:6.1f} dB  range RMSE grid {rows[-1]['grid_range_rmse']:.3g} m, "
              f"refined {rows[-1]['refined_range_rmse']:.3g} m, CRB {rows[-1]['crb_range']:.3g} m",
              flush=True)
    results[name] = {"params": p.summary(), "trials": TRIALS, "rows": rows,
                     "runtime_s": round(time.time() - t0, 1)}

with open(RESULTS / "e2_accuracy_vs_snr.json", "w") as f:
    json.dump(results, f, indent=2)

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for col, (name, res) in enumerate(results.items()):
    rows = res["rows"]
    snr = [r["snr_db"] for r in rows]
    p = CONFIGS[name][0]
    for row_i, (q, unit, res_val) in enumerate((("range", "m", p.range_resolution),
                                                 ("velocity", "m/s", p.velocity_resolution))):
        ax = axes[row_i, col]
        ax.semilogy(snr, [r[f"grid_{q}_rmse"] for r in rows], "o-", ms=4,
                    label="Grid MLE (4x zero-padding)")
        ax.semilogy(snr, [r[f"refined_{q}_rmse"] for r in rows], "s-", ms=4,
                    label="Grid MLE + off-grid refinement")
        ax.semilogy(snr, [r[f"crb_{q}"] for r in rows], "k--", label="Cramer-Rao bound")
        ax.axhline(res_val / 4 / np.sqrt(12), color="grey", ls=":", lw=1,
                   label="Quantisation floor of the 4x grid")
        ax.set_xlabel("Per-element SNR (dB)")
        ax.set_ylabel(f"{q.capitalize()} RMSE ({unit})")
        ax.set_title(name, fontsize=10)
        if row_i == 0 and col == 0:
            ax.legend(fontsize=8)
fig.suptitle(f"Single-target accuracy vs SNR ({TRIALS} Monte Carlo runs per point)")
fig.tight_layout()
fig.savefig(RESULTS / "e2_accuracy_vs_snr.png")
