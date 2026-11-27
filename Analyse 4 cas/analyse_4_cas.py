# Analyse des 4 cas - Projet Modelling and System Analysis
#
#   Cas 1 : sans frottement, ressort 2 présent mais inactif (k2 = 0)
#   Cas 2 : avec frottement, ressort 2 présent mais inactif (k2 = 0)
#   Cas 3 : avec frottement, ressort 2 fixé à l'appui O (a = 0)
#   Cas 4 : avec frottement, ressort 2 fixé à la masse m (a = L)
#
# Remarque : l'énergie est ici adimensionnalisée par m*g*L (et pas par k2*l2*D
# comme dans le rapport), sinon elle diverge quand k2 = 0 (cas 1 et 2) et
# donne 0/0 quand a = 0 (cas 3, car xi = eta = 0).

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

pi = np.pi
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15,
                     "axes.labelsize": 14, "legend.fontsize": 12})

# ---------------- Paramètres de référence (ceux du code principal) ----------
gamma = 1      # sqrt(M/k2) / sqrt(L/g)
mu = 1         # sqrt(M/k1) / sqrt(L/g)
lambdA = 0.5   # l1 / D
sigma = 0.5    # l2 / D
alpha = 0.5    # h / D
delta = 1      # k2 l2 / (m g)
L_sur_D = 1.0  # L / D  (= xi/eta du code principal : 0.5/0.5)
nu_frot = 0.5  # coefficient de frottement utilisé quand "avec frottement"

# R = M D^2 / (m L^2) : rapport d'inerties, fixé par le système physique
# (il ne change pas quand on retire k2 ou qu'on déplace le point d'attache)
R = gamma**2 * delta / (sigma * L_sur_D)

# Conditions initiales [theta, dtheta, psi, dpsi]
U0 = [-1.0, 0.0, 0.6, 0.0]
duree = 30


def parametres_cas(k2_actif, a_sur_L, nu):
    """Retourne les coefficients des équations pour un cas donné."""
    eta = a_sur_L
    xi = a_sur_L * L_sur_D
    inv_g2 = 1 / gamma**2 if k2_actif else 0.0     # k2 = 0  ->  1/gamma^2 = 0
    c_theta = (delta * eta / sigma) if k2_actif else 0.0   # k2 = 0 -> delta = 0
    return dict(xi=xi, eta=eta, inv_g2=inv_g2, c_theta=c_theta, nu=nu)


def norme_r(theta, psi, xi):
    return np.sqrt(psi**2 + xi**2 + alpha**2
                   - 2 * xi * psi * np.sin(theta) - 2 * alpha * xi * np.cos(theta))


def systeme(tau, U, p):
    y1, y2, y3, y4 = U
    eps = 1 - sigma / norme_r(y1, y3, p["xi"])
    dy2 = (4 * pi**2 * p["c_theta"] * eps * (y3 * np.cos(y1) - alpha * np.sin(y1))
           - 4 * pi**2 * np.sin(y1))
    dy4 = (4 * pi**2 / mu**2 * (1 - y3 - lambdA)
           - 4 * pi**2 * p["inv_g2"] * eps * (y3 - p["xi"] * np.sin(y1))
           - p["nu"] * y4)
    return [y2, dy2, y4, dy4]


def energies(sol, p):
    th, dth, ps, dps = sol.y
    r = norme_r(th, ps, p["xi"])
    E_pendule = dth**2 / (8 * pi**2) + (1 - np.cos(th))          # cinétique + pesanteur
    E_masseM = R * dps**2 / (8 * pi**2) + R / (2 * mu**2) * (1 - ps - lambdA)**2
    E_ressort2 = R * p["inv_g2"] / 2 * (r - sigma)**2
    return E_pendule, E_masseM, E_ressort2


def equilibre(p, guess):
    def eqs(v):
        _, a, _, b = systeme(0, [v[0], 0, v[1], 0], {**p, "nu": 0})
        return [a, b]
    return fsolve(eqs, guess, xtol=1e-12)


cas = {
    "Case 1: no friction, inactive spring 2 (k2 = 0)": parametres_cas(False, 0.5, 0.0),
    "Case 2: with friction, inactive spring 2 (k2 = 0)": parametres_cas(False, 0.5, nu_frot),
    "Case 3: with friction, spring 2 attached at the pivot (a = 0)":      parametres_cas(True, 0.0, nu_frot),
    "Case 4: with friction, spring 2 attached to mass m (a = L)":      parametres_cas(True, 1.0, nu_frot),
}

for i, (nom, p) in enumerate(cas.items(), start=1):
    sol = solve_ivp(systeme, (0, duree), U0, args=(p,), method="RK45",
                    rtol=1e-9, atol=1e-11, dense_output=True)
    t = np.linspace(0, duree, 6000)
    sol.y = sol.sol(t)
    sol.t = t
    Ep, EM, E2 = energies(sol, p)
    Etot = Ep + EM + E2
    eq = equilibre(p, [0.0, 0.5])

    print(f"\n{nom}")
    print(f"  Equilibre : theta* = {eq[0]:.4f} rad, psi* = {eq[1]:.4f}")
    print(f"  Energie totale : debut = {Etot[0]:.4f}, fin = {Etot[-1]:.4f}")
    print(f"  Energie pendule : debut = {Ep[0]:.4f}, fin = {Ep[-1]:.4f}")
    print(f"  Energie masse M : debut = {EM[0]:.4f}, fin = {EM[-1]:.4f}")
    print(f"  Amplitude theta sur la derniere oscillation : "
          f"{np.ptp(sol.y[0][t > duree - 2]) / 2:.4f} rad")

    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(nom, fontsize=19)

    ax[0, 0].plot(t, sol.y[0], label=r"$\theta(\tau)$")
    ax[0, 0].plot(t, sol.y[2], label=r"$\psi(\tau)$")
    ax[0, 0].axhline(eq[0], color="tab:blue", ls=":", lw=1)
    ax[0, 0].axhline(eq[1], color="tab:orange", ls=":", lw=1)
    ax[0, 0].set_xlabel(r"$\tau$"); ax[0, 0].set_title("Time evolution")
    ax[0, 0].legend(loc="upper right"); ax[0, 0].grid(alpha=0.3)

    ax[0, 1].plot(t, Etot, "k", label="Total")
    ax[0, 1].plot(t, Ep, label="Pendulum (m)")
    ax[0, 1].plot(t, EM, label="Mass M + spring 1")
    ax[0, 1].plot(t, E2, label="Spring 2")
    ax[0, 1].set_xlabel(r"$\tau$"); ax[0, 1].set_ylabel(r"$E\,/\,(mgL)$")
    ax[0, 1].set_title("Energies"); ax[0, 1].legend(loc="center right", framealpha=0.95)
    ax[0, 1].grid(alpha=0.3)

    ax[1, 0].plot(sol.y[0], sol.y[1], lw=0.7, label=r"$\theta$")
    ax[1, 0].plot(sol.y[2], sol.y[3], lw=0.7, label=r"$\psi$")
    ax[1, 0].set_xlabel("Position"); ax[1, 0].set_ylabel(r"Velocity ($d/d\tau$)")
    ax[1, 0].set_title("Phase portraits"); ax[1, 0].legend()
    ax[1, 0].grid(alpha=0.3)

    ax[1, 1].plot(sol.y[0], sol.y[2], color="tab:purple", lw=0.7)
    ax[1, 1].plot(*U0[0::2], "go", label="start")
    ax[1, 1].plot(sol.y[0][-1], sol.y[2][-1], "rs", label="end")
    ax[1, 1].plot(*eq, "k*", ms=14, label="equilibrium")
    ax[1, 1].set_xlabel(r"$\theta$"); ax[1, 1].set_ylabel(r"$\psi$")
    ax[1, 1].set_title(r"Trajectory in the $(\theta, \psi)$ plane")
    ax[1, 1].legend(loc="upper left", bbox_to_anchor=(1.01, 1)); ax[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(f"cas_{i}.png", dpi=120)
    plt.close(fig)
