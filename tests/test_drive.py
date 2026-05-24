import math

import numpy as np
from qutip import basis, fidelity, ket2dm

from nvgf.evolve import initial_state, nv_plus, propagate, reduce_to_nv
from nvgf.hamiltonian import ModelParams, build_H, nv_pi_pulse
from nvgf.protocols import apply_gate, driven_pulse, pi_pulse_amplitude


def _decoupled_H(N: int) -> object:
    return build_H(N, ModelParams(omega_nv=0.0, omega_bath=1.0, A=0.0, Bx=0.0))


def test_rotation_angle_calibration_pi():
    N = 1
    H_bath = _decoupled_H(N)
    rho0 = initial_state(basis(2, 0), N)

    t_p = 0.5
    Omega = math.pi / t_p
    rho_final = driven_pulse(rho0, H_bath, N, Omega, t_p, axis="x")
    nv = reduce_to_nv(rho_final, N)

    pop1 = float(nv.full()[1, 1].real)
    assert abs(pop1 - 1.0) < 1e-6


def test_rotation_angle_calibration_half():
    N = 1
    H_bath = _decoupled_H(N)
    rho0 = initial_state(basis(2, 0), N)

    t_p = 0.5
    Omega = (math.pi / 2.0) / t_p
    rho_final = driven_pulse(rho0, H_bath, N, Omega, t_p, axis="x")
    nv = reduce_to_nv(rho_final, N)

    pop0 = float(nv.full()[0, 0].real)
    pop1 = float(nv.full()[1, 1].real)
    assert abs(pop0 - 0.5) < 1e-6
    assert abs(pop1 - 0.5) < 1e-6


def test_decoupled_X_gate_high_fidelity():
    N = 1
    H_bath = _decoupled_H(N)
    rho0 = initial_state(nv_plus(), N)

    t_p = 0.3
    rho_final = apply_gate(rho0, H_bath, N, "X", t_p)
    nv = reduce_to_nv(rho_final, N)

    ideal = ket2dm(nv_plus())
    assert fidelity(nv, ideal) > 0.999


def test_decoupled_X_gate_flips_zero_to_one():
    N = 1
    H_bath = _decoupled_H(N)
    rho0 = initial_state(basis(2, 0), N)

    t_p = 0.3
    rho_final = apply_gate(rho0, H_bath, N, "X", t_p)
    nv = reduce_to_nv(rho_final, N)

    ideal = ket2dm(basis(2, 1))
    assert fidelity(nv, ideal) > 0.999


def test_finite_pulse_approaches_instantaneous_limit():
    N = 1
    # A=0 keeps the bath decoupled, but omega_nv != 0 gives free NV precession,
    # so a finite pulse rotates around a tilted axis (sigma_x + small sigma_z
    # contribution). The discrepancy with the instantaneous flip then scales
    # with t_p and vanishes as t_p -> 0.
    H_bath = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.0, Bx=0.0))
    rho0 = initial_state(nv_plus(), N)

    P = nv_pi_pulse(N)
    rho_instant = P * rho0 * P.dag()
    nv_instant = reduce_to_nv(rho_instant, N)

    discrepancies = []
    for t_p in [0.1, 0.03, 0.01]:
        rho_finite = apply_gate(rho0, H_bath, N, "X", t_p)
        nv_finite = reduce_to_nv(rho_finite, N)
        discrepancies.append((nv_finite - nv_instant).norm())

    assert discrepancies[-1] < 1e-2
    assert discrepancies[0] > discrepancies[1] > discrepancies[2]


def test_idle_is_pure_free_evolution():
    N = 1
    H_bath = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))
    rho0 = initial_state(nv_plus(), N)

    t_p = 0.7
    rho_idle = apply_gate(rho0, H_bath, N, "I", t_p)
    rho_free = propagate(rho0, H_bath, t_p)

    assert (rho_idle - rho_free).norm() < 1e-12


def test_finite_pulse_differs_from_instantaneous_under_coupled_bath():
    N = 1
    H_bath = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))
    rho0 = initial_state(nv_plus(), N)

    t_p = 0.5
    P = nv_pi_pulse(N)
    rho_instant = P * rho0 * P.dag()
    rho_finite = apply_gate(rho0, H_bath, N, "X", t_p)

    nv_instant = reduce_to_nv(rho_instant, N)
    nv_finite = reduce_to_nv(rho_finite, N)

    assert (nv_finite - nv_instant).norm() > 1e-6


def test_pi_pulse_amplitude_formula():
    assert abs(pi_pulse_amplitude(1.0) - math.pi) < 1e-15
    assert abs(pi_pulse_amplitude(0.5) - 2 * math.pi) < 1e-15


def test_unsupported_gate_raises():
    import pytest

    N = 1
    H_bath = _decoupled_H(N)
    rho0 = initial_state(basis(2, 0), N)
    with pytest.raises(ValueError):
        apply_gate(rho0, H_bath, N, "Z", t_p=0.3)
