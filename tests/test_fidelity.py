import numpy as np
import pytest
from qutip import basis, fidelity, ket2dm, qeye

from nvgf.evolve import nv_plus
from nvgf.hamiltonian import ModelParams
from nvgf.metrics import (
    average_gate_fidelity_process,
    average_gate_fidelity_stateavg,
    ideal_nv_output,
    nv_channel_kraus,
    state_fidelity_nv,
)


def test_fidelity_convention_identical_and_orthogonal():
    rho0 = ket2dm(basis(2, 0))
    rho1 = ket2dm(basis(2, 1))
    assert abs(fidelity(rho0, rho0) - 1.0) < 1e-12
    assert abs(fidelity(rho0, rho1)) < 1e-12


def test_no_bath_canary_X():
    params = ModelParams(omega_nv=0.0, omega_bath=1.0, A=0.0, Bx=0.0)
    F = average_gate_fidelity_stateavg("X", params, N=1, t_p=0.3)
    assert F > 0.999, f"decoupled X fidelity {F}"


def test_no_bath_canary_Y():
    params = ModelParams(omega_nv=0.0, omega_bath=1.0, A=0.0, Bx=0.0)
    F = average_gate_fidelity_stateavg("Y", params, N=1, t_p=0.3)
    assert F > 0.999


def test_no_bath_canary_idle():
    params = ModelParams(omega_nv=0.0, omega_bath=1.0, A=0.0, Bx=0.0)
    F = average_gate_fidelity_stateavg("I", params, N=1, t_p=0.3)
    assert F > 0.999


def test_bath_costs_fidelity():
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    F = average_gate_fidelity_stateavg("X", params, N=1, t_p=1.0)
    assert 0.0 < F < 0.999, f"expected bath to drop fidelity, got F={F}"


def test_idle_fidelity_degrades_with_bath():
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    F_short = average_gate_fidelity_stateavg("I", params, N=1, t_p=0.1)
    F_long = average_gate_fidelity_stateavg("I", params, N=1, t_p=5.0)
    assert F_long < F_short, f"F_long={F_long} should be < F_short={F_short}"


def test_state_fidelity_matches_ideal_for_X_on_plus():
    params = ModelParams(omega_nv=0.0, omega_bath=1.0, A=0.0, Bx=0.0)
    F = state_fidelity_nv("X", nv_plus(), params, N=1, t_p=0.3)
    assert F > 0.999


def test_ideal_nv_output_for_X_flips_basis_states():
    rho1 = ideal_nv_output("X", basis(2, 0))
    assert (rho1 - ket2dm(basis(2, 1))).norm() < 1e-12
    rho0 = ideal_nv_output("X", basis(2, 1))
    assert (rho0 - ket2dm(basis(2, 0))).norm() < 1e-12


def test_channel_is_cptp():
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    kraus = nv_channel_kraus("X", params, N=1, t_p=1.0)
    s = sum(K.dag() * K for K in kraus)
    I = qeye(2)
    assert (s - I).norm() < 1e-6, f"Σ K†K - I norm = {(s - I).norm()}"


def test_process_and_state_average_consistent():
    # qutip.average_gate_fidelity uses the squared (Schumacher) convention:
    # F_avg = E_psi[<psi_target|sigma|psi_target>] = E_psi[Uhlmann(psi, sigma)^2].
    # Our state_fidelity_nv uses the sqrt Uhlmann form (per spec), so we square
    # before averaging. The 6 axis states are a qubit 2-design, so their
    # discrete mean equals the Haar average exactly (in expectation).
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    plus_i = (basis(2, 0) + 1j * basis(2, 1)).unit()
    minus_i = (basis(2, 0) - 1j * basis(2, 1)).unit()
    inputs = [basis(2, 0), basis(2, 1), nv_plus(), (basis(2, 0) - basis(2, 1)).unit(), plus_i, minus_i]

    mean_F_sq = float(np.mean(
        [state_fidelity_nv("X", psi, params, N=1, t_p=1.0) ** 2 for psi in inputs]
    ))
    F_proc = average_gate_fidelity_process("X", params, N=1, t_p=1.0)
    assert abs(mean_F_sq - F_proc) < 1e-3, f"mean(F^2)={mean_F_sq} vs F_proc={F_proc}"
