from __future__ import annotations

import numpy as np

from fdmnes_mcp import spectrum

from .conftest import FIXTURES


def test_normalize_gives_unit_step_at_the_edge():
    e = np.arange(-40.0, 80.0, 0.5)
    mu = 0.1 + 0.001 * e + 2.0 / (1 + np.exp(-(e - 3.0) / 1.5))
    n = spectrum.normalize(e, mu)
    assert n["normalized"] and abs(n["e0_eV"] - 3.0) < 0.6
    assert abs(n["edge_step"] - 2.0) < 0.1
    assert abs(np.mean(n["mu_norm"][e > 50]) - 1.0) < 0.1


def test_reads_fdmnes_conv_file():
    e, mu, header = spectrum.read_two_columns(FIXTURES / "cu_conv_fdmnes.txt")
    assert header.startswith("Energy") and len(e) == 101
    assert e[0] == -10.0 and e[-1] == 40.0
    assert abs(mu[0] - 1.7774735e-03) < 1e-12 and abs(mu[-1] - 9.6604536e-02) < 1e-12
