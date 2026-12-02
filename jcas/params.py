"""OFDM frame parameters and the radar performance figures that follow from them."""

from dataclasses import dataclass

from scipy.constants import speed_of_light as C


@dataclass(frozen=True)
class OFDMParams:
    """One OFDM frame: N subcarriers by M symbols.

    Attributes:
        name: Label used in plots and tables.
        carrier_frequency: f_c in Hz.
        num_subcarriers: N.
        subcarrier_spacing: Delta f in Hz.
        num_symbols: M.
        guard_fraction: Cyclic prefix length as a fraction of 1/Delta f.
    """

    name: str
    carrier_frequency: float
    num_subcarriers: int
    subcarrier_spacing: float
    num_symbols: int
    guard_fraction: float

    @property
    def bandwidth(self) -> float:
        """B = N * Delta f."""
        return self.num_subcarriers * self.subcarrier_spacing

    @property
    def symbol_duration(self) -> float:
        """T_O = 1/Delta f + T_G, the OFDM symbol length including the cyclic prefix."""
        return (1.0 + self.guard_fraction) / self.subcarrier_spacing

    @property
    def range_resolution(self) -> float:
        """c / (2 B)."""
        return C / (2.0 * self.bandwidth)

    @property
    def max_range(self) -> float:
        """Unambiguous range c / (2 Delta f)."""
        return C / (2.0 * self.subcarrier_spacing)

    @property
    def velocity_resolution(self) -> float:
        """c / (2 f_c M T_O)."""
        return C / (2.0 * self.carrier_frequency * self.num_symbols * self.symbol_duration)

    @property
    def max_velocity(self) -> float:
        """Unambiguous speed: |v| < c / (4 f_c T_O)."""
        return C / (4.0 * self.carrier_frequency * self.symbol_duration)

    def summary(self) -> dict:
        """Derived figures, rounded for tables."""
        return {
            "bandwidth_MHz": self.bandwidth / 1e6,
            "symbol_duration_us": self.symbol_duration * 1e6,
            "range_resolution_m": self.range_resolution,
            "max_range_m": self.max_range,
            "velocity_resolution_mps": self.velocity_resolution,
            "max_velocity_mps": self.max_velocity,
        }


# Wideband 24 GHz ISM-band configuration (Braun et al. 2011, Table II; Sturm & Wiesbeck 2011).
WIDEBAND_24GHZ = OFDMParams(
    name="Wideband 24 GHz",
    carrier_frequency=24e9,
    num_subcarriers=1024,
    subcarrier_spacing=90.909e3,
    num_symbols=256,
    guard_fraction=1 / 8,
)

# Narrowband IEEE 802.11p-like configuration (Braun et al. 2011, Table II).
NARROWBAND_5_9GHZ = OFDMParams(
    name="Narrowband 5.9 GHz (802.11p-like)",
    carrier_frequency=5.9e9,
    num_subcarriers=52,
    subcarrier_spacing=78.125e3,
    num_symbols=256,
    guard_fraction=1 / 4,
)
