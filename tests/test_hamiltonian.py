import pytest
from qutip import commutator, qeye, sigmax, sigmaz, tensor

from nvgf.hamiltonian import ModelParams, build_H, embedded_op, nv_pi_pulse


@pytest.mark.parametrize("N", [1, 2, 3])
def test_dimensions(N):
    H = build_H(N, ModelParams())
    dim = 2 ** (N + 1)
    assert H.shape == (dim, dim)


@pytest.mark.parametrize("N", [1, 2, 3])
def test_hermiticity(N):
    H = build_H(N, ModelParams(omega_nv=1.3, omega_bath=0.7, A=0.2, Bx=0.4))
    assert H.isherm
    assert (H - H.dag()).norm() < 1e-12


def test_embedding_correctness():
    assert embedded_op(sigmax(), 0, 1) == tensor(sigmax(), qeye(2))
    assert embedded_op(sigmax(), 1, 1) == tensor(qeye(2), sigmax())


def test_hand_computed_N1():
    params = ModelParams(omega_nv=2.0, omega_bath=2.0, A=0.5, Bx=0.0)
    H = build_H(1, params)
    expected = (
        tensor(sigmaz(), qeye(2))
        + tensor(qeye(2), sigmaz())
        + 0.5 * tensor(sigmaz(), sigmaz())
    )
    assert (H - expected).norm() < 1e-12


def test_bx_breaks_bath_z_conservation():
    bath_z = embedded_op(sigmaz(), 1, 1)

    H_off = build_H(1, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.1, Bx=0.0))
    assert commutator(H_off, bath_z).norm() < 1e-12

    H_on = build_H(1, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.1, Bx=0.5))
    assert commutator(H_on, bath_z).norm() > 1e-9


def test_nv_pi_pulse_shape_and_action():
    N = 2
    pulse = nv_pi_pulse(N)
    assert pulse.shape == (2 ** (N + 1), 2 ** (N + 1))
    assert pulse == tensor(sigmax(), qeye(2), qeye(2))
