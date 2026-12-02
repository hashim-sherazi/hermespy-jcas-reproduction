import numpy as np
import pytest

from jcas import (WIDEBAND_24GHZ, NARROWBAND_5_9GHZ, Target, qpsk_symbols, radar_receive,
                  divide, estimate_single_target)


def test_derived_figures_match_paper_table():
    p = WIDEBAND_24GHZ
    assert p.bandwidth == pytest.approx(93.09e6, rel=1e-3)
    assert p.range_resolution == pytest.approx(1.61, abs=0.01)
    assert p.max_range == pytest.approx(1649, abs=2)
    assert NARROWBAND_5_9GHZ.range_resolution == pytest.approx(36.9, abs=0.2)


@pytest.mark.parametrize("refine", [False, True])
def test_noiseless_target_is_found(refine):
    p = WIDEBAND_24GHZ
    rng = np.random.default_rng(0)
    tx, _ = qpsk_symbols(p, rng)
    target = Target(range=73.3, velocity=-12.7)
    rx = radar_receive(p, tx, [target], snr_db=60, rng=rng)
    est = estimate_single_target(p, divide(rx, tx), refine=refine)
    tol_r = p.range_resolution / 4 if not refine else 1e-3
    tol_v = p.velocity_resolution / 4 if not refine else 1e-3
    assert est.range == pytest.approx(target.range, abs=tol_r)
    assert est.velocity == pytest.approx(target.velocity, abs=tol_v)
