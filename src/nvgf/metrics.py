"""Fidelity and diagnostic metrics."""

from collections.abc import Sequence

import numpy as np
from qutip import Qobj, basis, fidelity, ket2dm, sigmax, sigmay, tracedist

from nvgf.evolve import initial_state, nv_minus, nv_plus, reduce_to_nv
from nvgf.hamiltonian import ModelParams, build_H, drive_hamiltonian
from nvgf.protocols import apply_gate, hahn_echo, pi_pulse_amplitude


def trace_distance(rho1: Qobj, rho2: Qobj) -> float:
    return float(tracedist(rho1, rho2))


def trace_distance_pair(
    H: Qobj,
    tau: float,
    N: int,
    bath_state: Qobj | None = None,
) -> float:
    rho_plus_0 = initial_state(nv_plus(), N, bath_state=bath_state)
    rho_minus_0 = initial_state(nv_minus(), N, bath_state=bath_state)

    rho_plus_t = reduce_to_nv(hahn_echo(rho_plus_0, H, tau, N), N)
    rho_minus_t = reduce_to_nv(hahn_echo(rho_minus_0, H, tau, N), N)

    return trace_distance(rho_plus_t, rho_minus_t)


def blp_measure(D_values: Sequence[float]) -> float:
    D = np.asarray(D_values, dtype=float)
    if D.size < 2:
        return 0.0
    diffs = np.diff(D)
    return float(np.sum(np.clip(diffs, 0.0, None)))


def blp_for_params(
    params: ModelParams,
    N: int,
    tau_max: float,
    n_tau: int,
) -> float:
    H = build_H(N, params)
    taus = np.linspace(0.0, tau_max, n_tau)
    bath0 = basis(2, 0)
    D = [trace_distance_pair(H, float(t), N, bath_state=bath0) for t in taus]
    return blp_measure(D)


def _six_axis_states() -> list[Qobj]:
    plus_i = (basis(2, 0) + 1j * basis(2, 1)).unit()
    minus_i = (basis(2, 0) - 1j * basis(2, 1)).unit()
    return [basis(2, 0), basis(2, 1), nv_plus(), nv_minus(), plus_i, minus_i]


def ideal_nv_output(target: str, nv_ket: Qobj) -> Qobj:
    if target == "I":
        out_ket = nv_ket
    elif target == "X":
        out_ket = sigmax() * nv_ket
    elif target == "Y":
        out_ket = sigmay() * nv_ket
    else:
        raise ValueError(f"unsupported target {target!r}")
    return ket2dm(out_ket)


def actual_nv_output(
    target: str,
    nv_ket: Qobj,
    params: ModelParams,
    N: int,
    t_p: float,
) -> Qobj:
    H_bath = build_H(N, params)
    rho0 = initial_state(nv_ket, N)
    rho_final = apply_gate(rho0, H_bath, N, target, t_p)
    return reduce_to_nv(rho_final, N)


def state_fidelity_nv(
    target: str,
    nv_ket: Qobj,
    params: ModelParams,
    N: int,
    t_p: float,
) -> float:
    ideal = ideal_nv_output(target, nv_ket)
    actual = actual_nv_output(target, nv_ket, params, N, t_p)
    return float(fidelity(ideal, actual))


def average_gate_fidelity_stateavg(
    target: str,
    params: ModelParams,
    N: int,
    t_p: float,
    input_states: Sequence[Qobj] | None = None,
) -> float:
    if input_states is None:
        input_states = _six_axis_states()
    vals = [state_fidelity_nv(target, psi, params, N, t_p) for psi in input_states]
    return float(np.mean(vals))


def nv_channel_kraus(
    target: str,
    params: ModelParams,
    N: int,
    t_p: float,
) -> list[Qobj]:
    # Channel form: rho_NV -> Tr_bath[U(rho_NV ⊗ |0..0><0..0|) U†]. The Kraus
    # operators of this map are K_k = <k_bath| U |0..0_bath>, one per bath
    # basis state. We extract them by reshaping U's matrix on the
    # (NV, bath) tensor structure and slicing the bath_in = 0 column.
    H_bath = build_H(N, params)
    if target == "I":
        H_total = H_bath
    else:
        Omega = pi_pulse_amplitude(t_p)
        H_total = H_bath + drive_hamiltonian(N, Omega, axis=target.lower())
    U = (-1j * H_total * t_p).expm().full()

    d_nv = 2
    d_bath = 2**N
    U_r = U.reshape(d_nv, d_bath, d_nv, d_bath)
    return [Qobj(U_r[:, k, :, 0]) for k in range(d_bath)]


def average_gate_fidelity_process(
    target: str,
    params: ModelParams,
    N: int,
    t_p: float,
) -> float:
    from qutip import average_gate_fidelity, kraus_to_super, sigmay as _sigmay

    kraus = nv_channel_kraus(target, params, N, t_p)
    super_op = kraus_to_super(kraus)

    if target == "I":
        U_target = Qobj(np.eye(2))
    elif target == "X":
        U_target = sigmax()
    elif target == "Y":
        U_target = _sigmay()
    else:
        raise ValueError(f"unsupported target {target!r}")

    return float(average_gate_fidelity(super_op, target=U_target))
