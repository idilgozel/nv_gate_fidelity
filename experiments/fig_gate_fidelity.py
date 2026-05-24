"""Figure: average gate fidelity vs bath coupling A.

What you should see: fidelity = 1 at A=0 (bath decoupled, no error source),
then monotonically falling as the NV-bath coupling grows. Idle and X-gate
curves both decay; idle falls faster because the bath gets a full t_p of
uninterrupted action on the qubit phase.

We set omega_nv=0 here on purpose: free NV precession during a finite pulse
*also* costs fidelity (the rotation axis tilts; idle picks up a Z phase), but
that's a *gate-engineering* error, not a bath error. Zeroing omega_nv isolates
the bath as the sole knob so the plot answers exactly the question "how much
fidelity does the coupled bath cost?" Bx=0.4 keeps the bath dynamic.
"""

from pathlib import Path

import numpy as np

from nvgf.hamiltonian import ModelParams
from nvgf.metrics import average_gate_fidelity_stateavg
from nvgf.style import PALETTE, apply_style, save_figure


def main() -> Path:
    apply_style()
    import matplotlib.pyplot as plt

    N = 1
    t_p = 1.0
    Bx = 0.4
    A_values = np.linspace(0.0, 0.6, 25)

    F_X = []
    F_I = []
    for A in A_values:
        params = ModelParams(omega_nv=0.0, omega_bath=1.0, A=float(A), Bx=Bx)
        F_X.append(average_gate_fidelity_stateavg("X", params, N, t_p))
        F_I.append(average_gate_fidelity_stateavg("I", params, N, t_p))

    fig, ax = plt.subplots()
    ax.plot(A_values, F_X, color=PALETTE["non_markovian"], marker="o", markersize=3, label="X gate")
    ax.plot(A_values, F_I, color=PALETTE["markovian"], marker="s", markersize=3, label="Idle (I)")
    ax.axhline(0.99, color=PALETTE["accent"], linestyle=":", linewidth=1, label="F = 0.99")
    ax.set_xlabel("NV-bath coupling A")
    ax.set_ylabel("average gate fidelity")
    ax.set_ylim(0.55, 1.02)
    ax.set_title(f"Gate fidelity vs bath coupling (Bx={Bx}, t_p={t_p})")
    ax.legend(loc="lower left")

    out = Path(__file__).parent / "gate_fidelity.png"
    save_figure(fig, out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
