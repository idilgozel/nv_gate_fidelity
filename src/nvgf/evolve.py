"""Time evolution routines."""

from qutip import Qobj, basis, ket2dm, tensor


def nv_plus() -> Qobj:
    return (basis(2, 0) + basis(2, 1)).unit()


def nv_minus() -> Qobj:
    return (basis(2, 0) - basis(2, 1)).unit()


def initial_state(nv_state: Qobj, N: int, bath_state: Qobj | None = None) -> Qobj:
    if bath_state is None:
        bath_state = basis(2, 0)
    factors = [nv_state] + [bath_state] * N
    psi = tensor(factors)
    return ket2dm(psi)


def propagate(rho0: Qobj, H: Qobj, t: float) -> Qobj:
    U = (-1j * H * t).expm()
    return U * rho0 * U.dag()


def reduce_to_nv(rho_full: Qobj, N: int) -> Qobj:
    return rho_full.ptrace(0)
