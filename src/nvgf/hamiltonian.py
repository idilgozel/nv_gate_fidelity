"""Hamiltonian construction utilities."""

from dataclasses import dataclass

from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, tensor


@dataclass
class ModelParams:
    omega_nv: float = 1.0
    omega_bath: float = 1.0
    A: float = 0.1
    Bx: float = 0.0


def embedded_op(op: Qobj, site: int, N: int) -> Qobj:
    if site < 0 or site > N:
        raise ValueError(f"site {site} out of range for N={N} (valid: 0..{N})")
    factors = [qeye(2)] * (N + 1)
    factors[site] = op
    return tensor(factors)


def build_H(N: int, params: ModelParams) -> Qobj:
    sz = sigmaz()
    sx = sigmax()

    H = (params.omega_nv / 2.0) * embedded_op(sz, 0, N)

    nv_sz = embedded_op(sz, 0, N)
    for i in range(1, N + 1):
        H += (params.omega_bath / 2.0) * embedded_op(sz, i, N)
        if params.Bx != 0.0:
            H += params.Bx * embedded_op(sx, i, N)
        H += params.A * nv_sz * embedded_op(sz, i, N)

    return H


def nv_pi_pulse(N: int) -> Qobj:
    return embedded_op(sigmax(), 0, N)


def drive_hamiltonian(N: int, Omega: float, axis: str = "x") -> Qobj:
    # Rotating-frame, on-resonance drive under the RWA: the lab-frame cos(omega t)
    # term becomes the time-independent (Omega/2)*sigma_axis on the NV.
    if axis == "x":
        sigma = sigmax()
    elif axis == "y":
        sigma = sigmay()
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    return (Omega / 2.0) * embedded_op(sigma, 0, N)
