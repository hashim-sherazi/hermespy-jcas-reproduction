"""OFDM joint communication and sensing (JCAS) building blocks in NumPy."""

from .params import OFDMParams, WIDEBAND_24GHZ, NARROWBAND_5_9GHZ
from .ofdm import Target, qpsk_symbols, radar_receive
from .radar import RadarEstimate, divide, range_doppler_map, estimate_single_target
from .bounds import crb_range_std, crb_velocity_std

__all__ = [
    "OFDMParams", "WIDEBAND_24GHZ", "NARROWBAND_5_9GHZ", "Target", "qpsk_symbols",
    "radar_receive", "RadarEstimate", "divide", "range_doppler_map",
    "estimate_single_target", "crb_range_std", "crb_velocity_std",
]
