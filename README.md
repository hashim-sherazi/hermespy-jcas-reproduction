# OFDM joint communication and sensing: reproducing classic OFDM radar results

One OFDM frame does two jobs. It carries QPSK data to a receiver, and its echo tells the
transmitter where targets are and how fast they move. This repository reproduces the core
results of the OFDM radar papers by Sturm and Wiesbeck (2011) and Braun et al. (2011), in
plain NumPy, as preparation for working with the
[HermesPy](https://github.com/Barkhausen-Institut/hermespy) link-level simulator.

**Main result:** the off-grid maximum-likelihood estimator reaches the Cramér-Rao bound for
range and speed above an SNR threshold. The 4x zero-padded grid estimator used in the papers
stops at its quantisation floor instead.

![Accuracy vs SNR](results/e2_accuracy_vs_snr.png)

## What is reproduced

| # | Experiment | Reproduces | Result |
|---|---|---|---|
| E1 | Range-Doppler map of three targets | Radar processing by element-wise division and a 2D FFT (Sturm and Wiesbeck 2011); resolution c/2B | Two targets one range cell (1.61 m) apart are resolved |
| E2 | Range and speed RMSE vs SNR, 150 Monte Carlo runs per point | SNR threshold and quantisation floor of the ML estimator (Braun et al. 2011, Fig. 1) | Off-grid MLE within ±11% of the CRB above threshold; grid MLE flat at its quantisation floor |
| E3 | QPSK bit error rate on the same frame | The frame is a working communication link | Matches theory, for example 1.84e-4 simulated vs 1.91e-4 theory at Eb/N0 = 8 dB |

### Parameters (Braun et al. 2011, Table II)

| | Wideband 24 GHz | Narrowband 5.9 GHz (802.11p-like) |
|---|---|---|
| Subcarriers N × symbols M | 1024 × 256 | 52 × 256 |
| Subcarrier spacing | 90.909 kHz | 78.125 kHz |
| Bandwidth | 93.1 MHz | 4.06 MHz |
| Range resolution c/2B | 1.61 m | 36.9 m |
| Unambiguous range | 1649 m | 1919 m |
| Speed resolution | 1.97 m/s | 6.21 m/s |

All derived values are computed in [`jcas/params.py`](jcas/params.py) and checked in the tests.

## Results in numbers

| | Wideband 24 GHz | Narrowband 5.9 GHz |
|---|---|---|
| SNR threshold (per element) | about −36 dB | about −24 dB |
| Same threshold after processing gain (10·log10 NM) | about 18 dB | about 17 dB |
| Grid MLE range RMSE at high SNR | 0.117 m (floor: 0.116 m) | 2.62 m (floor: 2.66 m) |
| Off-grid MLE range RMSE at highest SNR | 0.0070 m (CRB 0.0069 m) | 0.133 m (CRB 0.125 m) |

Three observations:

1. **The threshold sits at the same integrated SNR.** Both frames break down at about 17–18 dB
   after the 2D FFT's processing gain. The wideband frame tolerates 12 dB less per-element SNR
   only because it has 20 times more elements.
2. **The grid estimator's error is quantisation, not noise.** Its floor equals the error of a
   uniform quantiser with a quarter-cell step, (ΔR/4)/√12, to within 1%.
3. **Refinement is cheap.** A bounded 1D search along each axis around the grid peak removes the
   floor and brings the estimator onto the bound.

E1 also shows a limit worth knowing: at exactly one cell spacing, each target's sidelobes
pull the other's peak about 0.25 m outward. Two targets are separated, but their estimated
ranges are biased.

![Range cut](results/e1_range_cut.png)

## Model and assumptions

- Point targets, free space, no inter-carrier interference (valid while the Doppler shift is far
  below the subcarrier spacing).
- White Gaussian noise; SNR is quoted per element of the N × M grid for a unit-amplitude target.
- Random QPSK data on every element, removed by element-wise division before radar processing.
- The CRB is the standard bound for a complex sinusoid (Rife and Boorstyn 1974), extended to M
  independent rows: var(ω) ≥ 6 / (ρ M N (N² − 1)).

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests
cd experiments
python e1_range_doppler_map.py
python e2_accuracy_vs_snr.py 150   # about 7 minutes on 2 CPU cores
python e3_comms_ber.py
```

## Repository layout

```
jcas/          params, transmit frame and target model, radar processing, CRB
experiments/   one script per experiment; figures and JSON go to results/
tests/         derived parameters and noiseless target recovery
```

## Next step: cross-check with HermesPy

HermesPy implements the same processing in `hermespy.jcas.OFDMRadar` and ships an example
with the same 24 GHz, 1024-subcarrier configuration. The plan is to run E1 and E2 through
HermesPy's `SingleTargetRadarChannel` and compare range estimates and accuracy with this
NumPy reference.

## References

- C. Sturm and W. Wiesbeck, "Waveform Design and Signal Processing Aspects for Fusion of Wireless
  Communications and Radar Sensing," *Proceedings of the IEEE*, vol. 99, no. 7, 2011.
- M. Braun, T. Schu, C. Sturm and F. K. Jondral, "On the Single-Target Accuracy of OFDM Radar
  Algorithms," IEEE PIMRC, 2011.
- D. Rife and R. Boorstyn, "Single-Tone Parameter Estimation from Discrete-Time Observations,"
  *IEEE Transactions on Information Theory*, vol. 20, no. 5, 1974.
