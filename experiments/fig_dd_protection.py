"""Figure: surviving |rho_01| vs storage time T, for several DD pulse counts.

What you should see: free induction (n=0) coherence wobbles between ~0.25
and ~0.5 — the single-spin bath causes oscillatory decoherence with revivals.
Hahn (n=1) flattens those oscillations partially; CPMG with more pulses (n=4,
n=8) pins the coherence near 0.5 across the whole storage window. This is the
protection effect — DD pulses interrupt bath-induced phase accumulation faster
than the bath can re-dephase, so the qubit remembers its initial coherence.
"""

from pathlib import Path

import numpy as np

from nvgf.evolve import nv_plus
from nvgf.hamiltonian import ModelParams, build_H
from nvgf.protocols import cpmg_sequence, free_induction
from nvgf.style import PALETTE, apply_style, save_figure


def main() -> Path:
    apply_style()
    import matplotlib.pyplot as plt

    N = 1
    t_p = 0.05
    params = ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=0.4)
    H = build_H(N, params)

    T_values = np.linspace(0.5, 12.0, 80)
    free = [free_induction(nv_plus(), H, N, T) for T in T_values]
    hahn = [cpmg_sequence(nv_plus(), H, N, T, t_p, 1) for T in T_values]
    cpmg4 = [cpmg_sequence(nv_plus(), H, N, T, t_p, 4) for T in T_values]
    cpmg8 = [cpmg_sequence(nv_plus(), H, N, T, t_p, 8) for T in T_values]

    fig, ax = plt.subplots()
    ax.plot(T_values, free, color=PALETTE["baseline"], label="free induction (n=0)")
    ax.plot(T_values, hahn, color=PALETTE["markovian"], label="Hahn (n=1)")
    ax.plot(T_values, cpmg4, color=PALETTE["accent"], label="CPMG (n=4)")
    ax.plot(T_values, cpmg8, color=PALETTE["non_markovian"], label="CPMG (n=8)")
    ax.axhline(0.5, color="black", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("storage time T")
    ax.set_ylabel(r"surviving $|\rho_{01}|$")
    ax.set_ylim(0.0, 0.55)
    ax.set_title("Dynamical decoupling protects NV coherence (Bx=0.4)")
    ax.legend(loc="lower left")

    out = Path(__file__).parent / "dd_protection.png"
    save_figure(fig, out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
