"""Cramer-Rao lower bounds for single-target range and speed estimation.

After element-wise division, the frame is a 2D complex sinusoid in white noise.
For an N x M grid with per-element SNR rho, the CRB on the angular frequency along
the N axis is 6 / (rho * M * N * (N^2 - 1)) (Rife and Boorstyn, 1974, extended to
M independent rows), and likewise along the M axis.
"""

import numpy as np
from scipy.constants import speed_of_light as C

from .params import OFDMParams


def crb_range_std(params: OFDMParams, snr_db: float) -> float:
    rho = 10 ** (snr_db / 10)
    n, m = params.num_subcarriers, params.num_symbols
    var_w = 6.0 / (rho * m * n * (n**2 - 1))
    return np.sqrt(var_w) * C / (4 * np.pi * params.subcarrier_spacing)


def crb_velocity_std(params: OFDMParams, snr_db: float) -> float:
    rho = 10 ** (snr_db / 10)
    n, m = params.num_subcarriers, params.num_symbols
    var_w = 6.0 / (rho * n * m * (m**2 - 1))
    return np.sqrt(var_w) * C / (4 * np.pi * params.carrier_frequency * params.symbol_duration)
