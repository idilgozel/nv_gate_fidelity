"""Figure: BLP non-Markovianity measure as a function of bath transverse field Bx.

What you should see: BLP ≈ 0 at Bx=0 (no bath dynamics → no memory), rises to a
single interior peak, then falls. Peak location depends on (A, omega_bath, the
swept tau-range); only its *existence* as an interior maximum is the invariant.
"""

from pathlib import Path

import numpy as np
from qutip import basis

from nvgf.hamiltonian import ModelParams, build_H
from nvgf.metrics import blp_measure, trace_distance_pair
from nvgf.style import PALETTE, apply_style, save_figure


def _blp_at_Bx(Bx: float, N: int, taus: np.ndarray) -> float:
    H = build_H(N, ModelParams(omega_nv=1.0, omega_bath=1.0, A=0.3, Bx=Bx))
    D = [trace_distance_pair(H, t, N, bath_state=basis(2, 0)) for t in taus]
    return blp_measure(D)


def main() -> Path:
    apply_style()
    import matplotlib.pyplot as plt

    N = 1
    taus = np.linspace(0.0, 30.0, 200)
    Bx_values = np.linspace(0.0, 1.5, 31)

    blp = np.array([_blp_at_Bx(Bx, N, taus) for Bx in Bx_values])

    peak_idx = int(np.argmax(blp))
    Bx_peak = Bx_values[peak_idx]
    blp_peak = blp[peak_idx]

    fig, ax = plt.subplots()
    ax.plot(Bx_values, blp, color=PALETTE["non_markovian"], marker="o", markersize=3)
    ax.axvline(Bx_peak, color=PALETTE["accent"], linestyle=":", linewidth=1)
    ax.annotate(
        f"peak: Bx={Bx_peak:.3f}\nBLP={blp_peak:.3f}",
        xy=(Bx_peak, blp_peak),
        xytext=(10, -10),
        textcoords="offset points",
        color=PALETTE["accent"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=0.8),
    )
    ax.set_xlabel("bath transverse field Bx")
    ax.set_ylabel("BLP non-Markovianity")
    ax.set_title("BLP measure vs bath dynamics strength")

    out = Path(__file__).parent / "blp_sweep.png"
    save_figure(fig, out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
