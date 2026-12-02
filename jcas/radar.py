"""OFDM radar processing: element-wise division, 2D periodogram, single-target estimation."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import speed_of_light as C
from scipy.optimize import minimize_scalar

from .params import OFDMParams


def divide(rx: np.ndarray, tx: np.ndarray) -> np.ndarray:
    """Remove the transmitted data: D = F_rx / F_tx. Leaves only the target response and noise."""
    return rx / tx


def range_doppler_map(
    params: OFDMParams, d: np.ndarray, oversampling: int = 1, window: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D periodogram |IFFT_n FFT_m D|^2, normalised to 1 at its peak.

    Returns (power map of shape (ranges, velocities), range axis in m, velocity axis in m/s).
    """
    n_sc, n_sym = d.shape
    if window:
        d = d * np.hanning(n_sc)[:, None] * np.hanning(n_sym)[None, :]
    n_r, n_v = oversampling * n_sc, oversampling * n_sym
    spectrum = np.fft.ifft(d, n=n_r, axis=0)
    spectrum = np.fft.fftshift(np.fft.fft(spectrum, n=n_v, axis=1), axes=1)
    power = np.abs(spectrum) ** 2
    power /= power.max()
    ranges = np.arange(n_r) * C / (2 * params.subcarrier_spacing * n_r)
    doppler = (np.arange(n_v) - n_v // 2) / (n_v * params.symbol_duration)
    velocities = doppler * C / (2 * params.carrier_frequency)
    return power, ranges, velocities


@dataclass(frozen=True)
class RadarEstimate:
    range: float
    velocity: float


def _to_physical(params: OFDMParams, w_range: float, w_doppler: float) -> RadarEstimate:
    """Convert normalised angular frequencies (rad/sample) to range and speed."""
    rng = (w_range % (2 * np.pi)) * C / (4 * np.pi * params.subcarrier_spacing)
    w_d = (w_doppler + np.pi) % (2 * np.pi) - np.pi
    vel = w_d * C / (4 * np.pi * params.carrier_frequency * params.symbol_duration)
    return RadarEstimate(rng, vel)


def estimate_single_target(
    params: OFDMParams, d: np.ndarray, oversampling: int = 4, refine: bool = False
) -> RadarEstimate:
    """Maximum-likelihood estimate of one target's range and speed.

    Grid MLE: peak of the zero-padded periodogram (oversampling x more points per axis),
    as in Braun et al. (2011). With refine=True the peak is then polished off-grid by
    maximising the periodogram along each axis in turn, which removes the grid's
    quantisation error.
    """
    n_sc, n_sym = d.shape
    n_r, n_v = oversampling * n_sc, oversampling * n_sym
    spectrum = np.fft.fft(np.fft.ifft(d, n=n_r, axis=0), n=n_v, axis=1)
    k, l = np.unravel_index(np.argmax(np.abs(spectrum)), spectrum.shape)
    w_r = 2 * np.pi * k / n_r            # range phase slope per subcarrier
    w_d = 2 * np.pi * l / n_v            # Doppler phase slope per symbol
    if refine:
        n = np.arange(n_sc)
        m = np.arange(n_sym)
        for _ in range(2):
            y = d @ np.exp(-1j * w_d * m)                     # collapse symbols
            res = minimize_scalar(lambda w: -np.abs(np.exp(1j * w * n) @ y),
                                  bounds=(w_r - np.pi / n_r, w_r + np.pi / n_r), method="bounded",
                                  options={"xatol": 1e-9})
            w_r = res.x
            z = np.exp(1j * w_r * n) @ d                      # collapse subcarriers
            res = minimize_scalar(lambda w: -np.abs(z @ np.exp(-1j * w * m)),
                                  bounds=(w_d - np.pi / n_v, w_d + np.pi / n_v), method="bounded",
                                  options={"xatol": 1e-9})
            w_d = res.x
    return _to_physical(params, w_r, w_d)
