"""Transmit frame and the received radar frame for point targets.

The model is the standard OFDM radar model of Sturm and Wiesbeck: a target at
range R with radial speed v multiplies the transmitted symbol on subcarrier n of
OFDM symbol m by

    b * exp(j 2 pi m T_O f_D) * exp(-j 2 pi n Delta f 2R/c),   f_D = 2 v f_c / c

Inter-carrier interference is ignored, which holds while f_D << Delta f.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import speed_of_light as C

from .params import OFDMParams


@dataclass(frozen=True)
class Target:
    """A point target: range in m, radial speed in m/s, complex amplitude."""

    range: float
    velocity: float
    amplitude: complex = 1.0


def qpsk_symbols(params: OFDMParams, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random QPSK frame of shape (N, M) with unit power, and the bits it carries (N, M, 2)."""
    bits = rng.integers(0, 2, size=(params.num_subcarriers, params.num_symbols, 2))
    symbols = ((1 - 2 * bits[..., 0]) + 1j * (1 - 2 * bits[..., 1])) / np.sqrt(2)
    return symbols, bits


def target_response(params: OFDMParams, target: Target) -> np.ndarray:
    """Per-element channel of one target on the (N, M) grid."""
    n = np.arange(params.num_subcarriers)[:, None]
    m = np.arange(params.num_symbols)[None, :]
    doppler = 2.0 * target.velocity * params.carrier_frequency / C
    delay = 2.0 * target.range / C
    return target.amplitude * np.exp(
        2j * np.pi * (m * params.symbol_duration * doppler - n * params.subcarrier_spacing * delay)
    )


def radar_receive(
    params: OFDMParams,
    tx: np.ndarray,
    targets: list[Target],
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Received frame after reflection by the targets plus white Gaussian noise.

    snr_db is the per-element SNR of a unit-amplitude target, before any processing gain.
    """
    channel = sum(target_response(params, t) for t in targets)
    noise_power = 10 ** (-snr_db / 10)
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(tx.shape) + 1j * rng.standard_normal(tx.shape)
    )
    return tx * channel + noise
