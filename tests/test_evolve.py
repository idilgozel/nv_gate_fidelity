import copy

import numpy as np
import pytest
from qutip import ket2dm, qeye

from nvgf.evolve import initial_state, nv_minus, nv_plus, propagate, reduce_to_nv
from nvgf.hamiltonian import ModelParams, build_H


@pytest.mark.parametrize("N", [1, 2])
def test_initial_state_structure(N):
    rho = initial_state(nv_plus(), N)
    dim = 2 ** (N + 1)

    assert rho.shape == (dim, dim)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-12

    eigs = rho.eigenenergies()
    assert eigs.min() > -1e-12

    nv_reduced = reduce_to_nv(rho, N)
    expected = ket2dm(nv_plus())
    assert (nv_reduced - expected).norm() < 1e-12


def test_unitarity_preserves_trace_and_purity():
    N = 1
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    H = build_H(N, params)
    rho0 = initial_state(nv_plus(), N)

    rho_t = propagate(rho0, H, t=1.7)

    assert abs(rho_t.tr() - 1.0) < 1e-10
    purity = (rho_t * rho_t).tr().real
    assert abs(purity - 1.0) < 1e-10


def test_no_coupling_no_decoherence():
    N = 1
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.0, Bx=0.0)
    H = build_H(N, params)
    rho0 = initial_state(nv_plus(), N)

    for t in [0.3, 1.1, 2.7, 5.0]:
        rho_t = propagate(rho0, H, t)
        nv_t = reduce_to_nv(rho_t, N)

        purity = (nv_t * nv_t).tr().real
        assert abs(purity - 1.0) < 1e-9, f"NV not pure at t={t}: purity={purity}"

        coherence = abs(nv_t.full()[0, 1])
        assert abs(coherence - 0.5) < 1e-9, f"|rho01| drifted at t={t}: {coherence}"


def test_dynamic_bath_causes_decoherence():
    N = 1
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    H = build_H(N, params)
    rho0 = initial_state(nv_plus(), N)

    times = np.linspace(0.0, 20.0, 200)
    purities = []
    coherences = []
    for t in times:
        nv_t = reduce_to_nv(propagate(rho0, H, t), N)
        purities.append((nv_t * nv_t).tr().real)
        coherences.append(abs(nv_t.full()[0, 1]))

    assert min(purities) < 0.99, f"min purity {min(purities)} >= 0.99 — bath failed to decohere NV"
    assert min(coherences) < 0.5 - 1e-3, f"min |rho01| {min(coherences)} >= 0.499 — coherence did not drop"


def test_static_eigenstate_bath_stays_coherent():
    N = 1
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.0)
    H = build_H(N, params)
    rho0 = initial_state(nv_plus(), N)

    for t in np.linspace(0.0, 10.0, 25):
        nv_t = reduce_to_nv(propagate(rho0, H, t), N)
        purity = (nv_t * nv_t).tr().real
        coherence = abs(nv_t.full()[0, 1])
        assert abs(purity - 1.0) < 1e-9, f"static-bath purity drifted at t={t}: {purity}"
        assert abs(coherence - 0.5) < 1e-9, f"static-bath |rho01| drifted at t={t}: {coherence}"


def test_propagator_is_unitary():
    N = 2
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    H = build_H(N, params)
    t = 2.1

    U = (-1j * H * t).expm()
    I_full = qeye([2] * (N + 1))
    assert (U.dag() * U - I_full).norm() < 1e-10


def test_propagate_does_not_mutate_input():
    N = 1
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    H = build_H(N, params)
    rho0 = initial_state(nv_plus(), N)
    rho0_before = copy.deepcopy(rho0)

    _ = propagate(rho0, H, t=1.3)

    assert (rho0 - rho0_before).norm() < 1e-14


def test_nv_minus_is_orthogonal_to_plus():
    overlap = nv_plus().dag() * nv_minus()
    assert abs(complex(overlap)) < 1e-12
