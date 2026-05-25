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


def _surviving_coherence(rho_full: Qobj, N: int) -> float:
    return float(abs(reduce_to_nv(rho_full, N).full()[0, 1]))


def free_induction(nv_ket: Qobj, H: Qobj, N: int, T: float) -> float:
    rho0 = initial_state(nv_ket, N)
    rho_final = propagate(rho0, H, T)
    return _surviving_coherence(rho_final, N)


def cpmg_sequence(
    nv_ket: Qobj,
    H: Qobj,
    N: int,
    T: float,
    t_p: float,
    n_pulses: int,
) -> float:
    if n_pulses < 0:
        raise ValueError("n_pulses must be >= 0")
    if n_pulses == 0:
        return free_induction(nv_ket, H, N, T)

    # CPMG centers at (k - 1/2) * T / n_pulses for k = 1..n_pulses. Free
    # evolution: T/(2n) before/after, T/n between centers. T is the total free
    # evolution time; finite pulses of duration t_p sit on top.
    first_last = T / (2.0 * n_pulses)
    between = T / n_pulses

    rho = initial_state(nv_ket, N)
    rho = propagate(rho, H, first_last)
    for k in range(n_pulses):
        rho = apply_gate(rho, H, N, "X", t_p)
        if k < n_pulses - 1:
            rho = propagate(rho, H, between)
    rho = propagate(rho, H, first_last)
    return _surviving_coherence(rho, N)


def hahn_sequence(
    nv_ket: Qobj,
    H: Qobj,
    N: int,
    T: float,
    t_p: float,
) -> float:
    return cpmg_sequence(nv_ket, H, N, T, t_p, n_pulses=1)


def dd_protection_curve(
    nv_ket: Qobj,
    params,
    N: int,
    T: float,
    t_p: float,
    pulse_counts,
) -> dict[int, float]:
    from nvgf.hamiltonian import build_H

    H = build_H(N, params)
    return {int(n): cpmg_sequence(nv_ket, H, N, T, t_p, int(n)) for n in pulse_counts}
