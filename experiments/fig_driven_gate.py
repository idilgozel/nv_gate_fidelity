"""Figure: NV Bloch components during a finite-duration driven X pulse.

What you should see: with the bath decoupled (A=0, omega_nv=0) and the NV
starting in |0>, <sigma_z> sweeps continuously from +1 to -1 over the pulse
window and <sigma_y> traces a single half-sine dip; <sigma_x> stays at 0.
This is the visual proof that we've replaced the instantaneous flip — which
would be a vertical line at t=t_p — with a real, time-resolved rotation.
"""

from pathlib import Path

import numpy as np
from qutip import basis, expect, sigmax, sigmay, sigmaz

from nvgf.evolve import initial_state, propagate, reduce_to_nv
from nvgf.hamiltonian import ModelParams, build_H, drive_hamiltonian
from nvgf.protocols import pi_pulse_amplitude
from nvgf.style import PALETTE, apply_style, save_figure


def main() -> Path:
    apply_style()
    import matplotlib.pyplot as plt

    N = 1
    t_p = 1.0
    Omega = pi_pulse_amplitude(t_p)

    H_bath = build_H(N, ModelParams(omega_nv=0.0, omega_bath=1.0, A=0.0, Bx=0.0))
    H_total = H_bath + drive_hamiltonian(N, Omega, axis="x")

    rho0 = initial_state(basis(2, 0), N)
    times = np.linspace(0.0, t_p, 200)

    sx_vals, sy_vals, sz_vals = [], [], []
    for t in times:
        nv = reduce_to_nv(propagate(rho0, H_total, t), N)
        sx_vals.append(float(expect(sigmax(), nv).real))
        sy_vals.append(float(expect(sigmay(), nv).real))
        sz_vals.append(float(expect(sigmaz(), nv).real))

    fig, ax = plt.subplots()
    ax.plot(times, sz_vals, color=PALETTE["non_markovian"], label=r"$\langle\sigma_z\rangle$")
    ax.plot(times, sy_vals, color=PALETTE["markovian"], label=r"$\langle\sigma_y\rangle$")
    ax.plot(times, sx_vals, color=PALETTE["baseline"], label=r"$\langle\sigma_x\rangle$")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("time within pulse")
    ax.set_ylabel("Bloch component")
    ax.set_ylim(-1.1, 1.1)
    ax.set_title(f"NV during driven X pulse (Ω·t_p = π, t_p = {t_p})")
    ax.legend(loc="center left")

    out = Path(__file__).parent / "driven_gate.png"
    save_figure(fig, out)
    plt.close(fig)
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
