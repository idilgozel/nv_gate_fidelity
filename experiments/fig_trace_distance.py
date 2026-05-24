"""Figure: trace distance D(2tau) for three bath configurations.

What you should see (physics, following the rule "physics over paper details"):
  - dynamic bath (Bx=0.4, bath |0>) — D dips and revives: non-Markovian.
  - static eigenstate bath (Bx=0, bath |0>) — D stays flat at 1.
  - static superposed bath (Bx=0, bath |+>) — D also stays flat at 1 (curve
    overlays the |0> case).

Why both static cases sit at D=1 (and the spec's "static |+> decays" claim
doesn't hold here):

  With Bx=0, [H, sigma_z_bath] = 0, so sigma_z_bath is conserved. ANY initial
  bath state decomposes into sigma_z-eigenstate branches; in each branch the
  sigma_z⊗sigma_z coupling acts on the NV as a *deterministic* z-field of ±A.
  The Hahn echo is built to cancel deterministic dephasing — after 2tau each
  branch refocuses and the joint state factorizes back to NV⊗bath, leaving the
  NV in exactly |±>. So D(rho+, rho-) = 1 for every static-bath initialization,
  not just the eigenstate. Pure-dephasing decay against a single static bath
  spin under a Hahn echo doesn't happen; you'd need an ensemble average over
  disorder, many bath spins, or a non-echo protocol to see Markovian decay.

Canonical Markovian baseline (used by later phases): the static |0> bath case
(D ≡ 1, BLP = 0). It is the cleanest "no memory backflow" reference in this
model. We are NOT using the |+>-bath case as the baseline because it is not
physically distinct here — both static initializations give the same trace
distance under a Hahn echo.
"""

from pathlib import Path

import numpy as np
from qutip import basis

from nvgf.hamiltonian import ModelParams, build_H
from nvgf.metrics import trace_distance_pair
from nvgf.style import PALETTE, apply_style, save_figure


def main() -> Path:
    apply_style()
    import matplotlib.pyplot as plt

    N = 1
    taus = np.linspace(0.0, 30.0, 300)

    H_dyn = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4))
    H_stat = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.0))

    bath_zero = basis(2, 0)
    bath_plus = (basis(2, 0) + basis(2, 1)).unit()

    D_dyn = [trace_distance_pair(H_dyn, t, N, bath_state=bath_zero) for t in taus]
    D_stat_zero = [trace_distance_pair(H_stat, t, N, bath_state=bath_zero) for t in taus]
    D_stat_plus = [trace_distance_pair(H_stat, t, N, bath_state=bath_plus) for t in taus]

    fig, ax = plt.subplots()
    ax.plot(
        2 * taus,
        D_dyn,
        color=PALETTE["non_markovian"],
        label="dynamic bath (Bx=0.4, |0>) — non-Markovian",
    )
    ax.plot(
        2 * taus,
        D_stat_zero,
        color=PALETTE["baseline"],
        linewidth=2.4,
        label="static bath, |0> (Markovian baseline)",
    )
    ax.plot(
        2 * taus,
        D_stat_plus,
        color=PALETTE["markovian"],
        linestyle="--",
        linewidth=1.2,
        label="static bath, |+> (overlaps |0>; echo refocuses both)",
    )
    ax.set_xlabel("total echo time 2τ")
    ax.set_ylabel("trace distance D(ρ+, ρ−)")
    ax.set_ylim(-0.02, 1.08)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Hahn-echo trace distance: static vs dynamic bath")

    out = Path(__file__).parent / "trace_distance.png"
    save_figure(fig, out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
