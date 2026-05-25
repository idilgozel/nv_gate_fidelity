"""The climax: DD effectiveness vs BLP non-Markovianity, swept over Bx.

For each value of the bath transverse field Bx we compute:
  - the BLP non-Markovianity measure (Phase 1c machinery, characterizes the
    bath's information-backflow signature)
  - DD benefit, averaged over a spread of storage times T in [1, 8]:
      mean_T [ CPMG_protected_coherence(T) - free_induction_coherence(T) ].
    The averaging is the point: at any single T, the bath-precession period
    can resonate (or anti-resonate) with the CPMG pulse spacing, producing
    fixed-T artifacts. Averaging over several bath-precession periods smooths
    those out so the curve reflects the bath's *intrinsic* non-Markovianity,
    not a particular sequence-timing accident.

What you should see (the project's headline correlation): DD benefit tracks
BLP. Where the bath has memory (BLP > 0), DD has something to refocus and the
benefit is large. At Bx=0 (no bath dynamics, BLP=0) the bath produces only a
deterministic phase that free induction barely loses — DD has nothing extra
to recover. The two curves should rise together; their detailed shapes
needn't match (BLP is a time-integrated property of D(t); DD benefit is a
time-averaged quantity) but the qualitative co-rise is the physical claim.
"""

from pathlib import Path

import numpy as np

from nvgf.evolve import nv_plus
from nvgf.hamiltonian import ModelParams, build_H
from nvgf.metrics import blp_for_params
from nvgf.protocols import cpmg_sequence, free_induction
from nvgf.style import PALETTE, apply_style, save_figure


def main() -> Path:
    apply_style()
    import matplotlib.pyplot as plt

    N = 1
    t_p = 0.05
    n_pulses = 8
    T_values = np.linspace(1.0, 8.0, 15)
    Bx_values = np.linspace(0.0, 1.5, 25)

    blp_vals = []
    dd_benefit = []
    for Bx in Bx_values:
        params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=float(Bx))
        H = build_H(N, params)

        blp_vals.append(blp_for_params(params, N, tau_max=20.0, n_tau=120))
        benefits = [
            cpmg_sequence(nv_plus(), H, N, float(T), t_p, n_pulses)
            - free_induction(nv_plus(), H, N, float(T))
            for T in T_values
        ]
        dd_benefit.append(float(np.mean(benefits)))

    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()

    p1, = ax1.plot(
        Bx_values, blp_vals,
        color=PALETTE["non_markovian"], marker="o", markersize=3,
        label="BLP non-Markovianity",
    )
    p2, = ax2.plot(
        Bx_values, dd_benefit,
        color=PALETTE["markovian"], marker="s", markersize=3,
        label=f"DD benefit (CPMG-{n_pulses}, averaged over T∈[1,8])",
    )

    ax1.set_xlabel("bath transverse field Bx")
    ax1.set_ylabel("BLP", color=PALETTE["non_markovian"])
    ax2.set_ylabel(
        r"$\langle|\rho_{01}|_{\mathrm{DD}} - |\rho_{01}|_{\mathrm{free}}\rangle_T$",
        color=PALETTE["markovian"],
    )
    ax1.tick_params(axis="y", labelcolor=PALETTE["non_markovian"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["markovian"])
    ax1.set_title("DD effectiveness tracks bath non-Markovianity")
    ax1.legend(handles=[p1, p2], loc="upper right")

    out = Path(__file__).parent / "dd_vs_blp_averaged.png"
    save_figure(fig, out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
