import numpy as np
from qutip import basis, ket2dm

from nvgf.evolve import nv_minus, nv_plus
from nvgf.hamiltonian import ModelParams, build_H
from nvgf.metrics import blp_measure, trace_distance, trace_distance_pair
from nvgf.protocols import echo_coherence


def test_trace_distance_identical_and_orthogonal():
    rho_plus = ket2dm(nv_plus())
    rho_minus = ket2dm(nv_minus())

    assert abs(trace_distance(rho_plus, rho_plus)) < 1e-12
    assert abs(trace_distance(rho_plus, rho_minus) - 1.0) < 1e-12


def test_trace_distance_pair_matches_2rho01_shortcut():
    N = 1
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))

    for tau in [0.3, 1.1, 2.7, 5.0]:
        D = trace_distance_pair(H, tau, N)
        coh = echo_coherence(nv_plus(), H, tau, N)
        assert abs(D - 2.0 * coh) < 1e-9, f"mismatch at tau={tau}: D={D}, 2|rho01|={2*coh}"


def test_blp_synthetic_known_value():
    val = blp_measure([1.0, 0.8, 0.9, 0.7, 0.75])
    assert abs(val - 0.15) < 1e-12


def test_blp_monotonic_decreasing_is_zero():
    val = blp_measure([1.0, 0.9, 0.7, 0.5, 0.2, 0.0])
    assert val == 0.0


def test_blp_static_eigenstate_bath_is_zero():
    N = 1
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.0))
    taus = np.linspace(0.0, 30.0, 80)
    D = [trace_distance_pair(H, t, N, bath_state=basis(2, 0)) for t in taus]
    assert blp_measure(D) < 1e-9


def test_blp_dynamic_bath_is_positive():
    N = 1
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))
    taus = np.linspace(0.0, 30.0, 200)
    D = [trace_distance_pair(H, t, N, bath_state=basis(2, 0)) for t in taus]
    assert blp_measure(D) > 0.05
