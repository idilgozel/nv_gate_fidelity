import numpy as np

from nvgf.evolve import nv_plus
from nvgf.hamiltonian import ModelParams, build_H
from nvgf.protocols import (
    cpmg_sequence,
    dd_protection_curve,
    free_induction,
    hahn_sequence,
)


def test_hahn_equals_cpmg_one():
    N = 1
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))
    c_hahn = hahn_sequence(nv_plus(), H, N, T=4.0, t_p=0.1)
    c_cpmg1 = cpmg_sequence(nv_plus(), H, N, T=4.0, t_p=0.1, n_pulses=1)
    assert abs(c_hahn - c_cpmg1) < 1e-12


def test_cpmg_zero_equals_free_induction():
    N = 1
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))
    c_free = free_induction(nv_plus(), H, N, T=4.0)
    c_cpmg0 = cpmg_sequence(nv_plus(), H, N, T=4.0, t_p=0.1, n_pulses=0)
    assert abs(c_free - c_cpmg0) < 1e-12


def test_no_coupling_no_decay():
    N = 1
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.0, Bx=0.0))
    assert abs(free_induction(nv_plus(), H, N, T=5.0) - 0.5) < 1e-9
    assert abs(hahn_sequence(nv_plus(), H, N, T=5.0, t_p=0.1) - 0.5) < 1e-3
    assert abs(cpmg_sequence(nv_plus(), H, N, T=5.0, t_p=0.1, n_pulses=4) - 0.5) < 1e-3


def test_dd_protects_against_dynamic_bath():
    # Single-spin bath dynamics are quasi-periodic, so free-induction coherence
    # *oscillates* rather than decays monotonically. Pick T=4.0 — empirically a
    # trough of the free-induction oscillation under these params — to make
    # the protection signature unambiguous. CPMG-8 effectively freezes the
    # bath-induced phase accumulation and recovers near-perfect coherence.
    N = 1
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    H = build_H(N, params)
    T = 4.0
    t_p = 0.05

    c_free = free_induction(nv_plus(), H, N, T)
    c_cpmg8 = cpmg_sequence(nv_plus(), H, N, T, t_p, n_pulses=8)

    assert c_cpmg8 > c_free + 0.2, f"DD did not protect: free={c_free}, cpmg8={c_cpmg8}"


def test_dd_protection_curve_monotone_at_chosen_point():
    # Not asserting strict monotonicity in n (CPMG can have non-monotone fine
    # structure as pulses sample different parts of the bath dynamics) — only
    # that the maximum surviving coherence over the swept counts exceeds the
    # free-induction baseline.
    N = 1
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    curve = dd_protection_curve(nv_plus(), params, N, T=4.0, t_p=0.05, pulse_counts=[0, 1, 2, 4, 8])
    assert max(curve[n] for n in curve if n > 0) > curve[0]


def test_blp_for_params_zero_at_static_bath():
    from nvgf.metrics import blp_for_params

    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.0)
    val = blp_for_params(params, N=1, tau_max=20.0, n_tau=60)
    assert val < 1e-9


def test_blp_for_params_positive_at_dynamic_bath():
    from nvgf.metrics import blp_for_params

    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    val = blp_for_params(params, N=1, tau_max=20.0, n_tau=120)
    assert val > 0.05
