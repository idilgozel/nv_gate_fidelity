from nvgf.evolve import initial_state, nv_plus
from nvgf.hamiltonian import ModelParams, build_H
from nvgf.protocols import echo_coherence, hahn_echo


def test_echo_with_zero_hamiltonian_preserves_coherence():
    N = 1
    H_zero = build_H(N, ModelParams(omega_nv=0.0, omega_bath=0.0, A=0.0, Bx=0.0))
    coh = echo_coherence(nv_plus(), H_zero, tau=1.7, N=N)
    assert abs(coh - 0.5) < 1e-12


def test_hahn_echo_does_not_mutate_input():
    N = 1
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))
    rho0 = initial_state(nv_plus(), N)
    rho0_snapshot = rho0.copy()
    _ = hahn_echo(rho0, H, tau=1.1, N=N)
    assert (rho0 - rho0_snapshot).norm() < 1e-14
