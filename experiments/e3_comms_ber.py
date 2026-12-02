"""E3: the same OFDM frame carries data. QPSK bit error rate over AWGN against theory."""

import json

import numpy as np
from scipy.special import erfc

from common import RESULTS, plt
from jcas import WIDEBAND_24GHZ, qpsk_symbols

p = WIDEBAND_24GHZ
rng = np.random.default_rng(3)
ebn0_db = np.arange(0, 11, 1.0)
measured = []
for e in ebn0_db:
    errors = bits_total = 0
    while errors < 500 and bits_total < 5e6:
        tx, bits = qpsk_symbols(p, rng)
        n0 = 1 / (2 * 10 ** (e / 10))               # Es = 1, Eb = 1/2
        rx = tx + np.sqrt(n0 / 2) * (rng.standard_normal(tx.shape) + 1j * rng.standard_normal(tx.shape))
        decided = np.stack([rx.real < 0, rx.imag < 0], axis=-1).astype(int)
        errors += int(np.sum(decided != bits))
        bits_total += bits.size
    measured.append(errors / bits_total)
theory = 0.5 * erfc(np.sqrt(10 ** (ebn0_db / 10)))

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(ebn0_db, measured, "o", label="Simulated (one 1024 x 256 frame per batch)")
ax.semilogy(ebn0_db, theory, "k-", label="Theory: Q(sqrt(2 Eb/N0))")
ax.set_xlabel("Eb/N0 (dB)")
ax.set_ylabel("Bit error rate")
ax.set_title("Communication link on the radar frame (QPSK, AWGN)")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "e3_comms_ber.png")
with open(RESULTS / "e3_comms_ber.json", "w") as f:
    json.dump({"ebn0_db": ebn0_db.tolist(), "ber": measured, "theory": theory.tolist()}, f, indent=2)
print(dict(zip(ebn0_db.tolist(), measured)))
