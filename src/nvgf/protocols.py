"""Control protocol definitions."""

import math

from qutip import Qobj

from nvgf.evolve import initial_state, propagate, reduce_to_nv
from nvgf.hamiltonian import drive_hamiltonian, nv_pi_pulse


def hahn_echo(rho0: Qobj, H: Qobj, tau: float, N: int) -> Qobj:
    rho = propagate(rho0, H, tau)
    P = nv_pi_pulse(N)
    rho = P * rho * P.dag()
    rho = propagate(rho, H, tau)
    return rho


def echo_coherence(
    nv_ket: Qobj,
    H: Qobj,
    tau: float,
    N: int,
    bath_state: Qobj | None = None,
) -> float:
    rho0 = initial_state(nv_ket, N, bath_state=bath_state)
    rho_final = hahn_echo(rho0, H, tau, N)
    nv_reduced = reduce_to_nv(rho_final, N)
    return float(abs(nv_reduced.full()[0, 1]))


def driven_pulse(
    rho: Qobj,
    H_bath: Qobj,
    N: int,
    Omega: float,
    t_p: float,
    axis: str = "x",
) -> Qobj:
    H_total = H_bath + drive_hamiltonian(N, Omega, axis)
    return propagate(rho, H_total, t_p)


def pi_pulse_amplitude(t_p: float) -> float:
    return math.pi / t_p


def apply_gate(
    rho: Qobj,
    H_bath: Qobj,
    N: int,
    target: str,
    t_p: float,
) -> Qobj:
    if target == "I":
        return propagate(rho, H_bath, t_p)
    if target in ("X", "Y"):
        Omega = pi_pulse_amplitude(t_p)
        axis = target.lower()
        return driven_pulse(rho, H_bath, N, Omega, t_p, axis=axis)
    raise ValueError(f"unsupported gate target {target!r}; supported: 'I', 'X', 'Y'")
