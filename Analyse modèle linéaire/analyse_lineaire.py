# Analyse de l'écart entre le modèle linéarisé et le modèle non linéaire
# en fonction de l'écart initial par rapport à l'équilibre stable

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ---------------- Paramètres adimensionnels ----------------
gamma = 1
mu = 1
xi = 0.5
lambdA = 0.5
nu = 0
sigma = 0.5
alpha = 0.5
delta = 1
eta = 0.5
pi = np.pi

# Point d'équilibre stable
theta_eq = 0.0
psi_eq = 0.5

# ---------------- Réglages de l'analyse ----------------
duree = 10                          # durée de chaque simulation (en tau)
t_eval = np.linspace(0, duree, 5001)
ecarts = np.logspace(-4, np.log10(0.3), 30)   # écarts initiaux d testés


# ---------------- Modèle non linéaire ----------------
def fonction_epsilon(theta, psi):
    r = np.sqrt(psi**2 + xi**2 + alpha**2
                - 2 * xi * psi * np.sin(theta)
                - 2 * alpha * xi * np.cos(theta))
    return 1 - sigma / r


def systeme_non_lineaire(tau, U):
    theta, dtheta, psi, dpsi = U
    eps = fonction_epsilon(theta, psi)

    ddtheta = (4 * pi**2 * (delta * eta / sigma) * eps
               * (psi * np.cos(theta) - alpha * np.sin(theta))
               - 4 * pi**2 * np.sin(theta))
    ddpsi = (4 * pi**2 / mu**2 * (1 - psi - lambdA)
             - 4 * pi**2 / gamma**2 * eps * (psi - xi * np.sin(theta))
             - nu * dpsi)

    return [dtheta, ddtheta, dpsi, ddpsi]


# ---------------- Modèle linéarisé (vitesses initiales nulles) ----------------
def solution_lineaire(tau, u0, v0):
    P1 = (u0 + v0) / 3 * np.cos(2 * pi * tau)
    P2 = (u0 - 2 * v0) / 3 * np.cos(pi * np.sqrt(10) * tau)
    return 2 * P1 + P2, P1 - P2


# ---------------- Écart maximal entre les deux modèles ----------------
def erreur_max(u0, v0):
    U0 = [theta_eq + u0, 0, psi_eq + v0, 0]
    sol = solve_ivp(systeme_non_lineaire, (0, duree), U0, t_eval=t_eval,
                    method="DOP853", rtol=1e-11, atol=1e-13)
    if not sol.success:
        raise RuntimeError(sol.message)

    u_lin, v_lin = solution_lineaire(sol.t, u0, v0)
    err_theta = np.max(np.abs(sol.y[0] - (theta_eq + u_lin)))
    err_psi = np.max(np.abs(sol.y[2] - (psi_eq + v_lin)))
    return err_theta, err_psi


# ---------------- Calculs ----------------
# Chaque cas indique quel DDL est écarté de l'équilibre : (facteur u0, facteur v0)
cas = [
    (r"Only $\theta$ displaced ($u_0=d,\ v_0=0$)", 1, 0, "tab:blue", "o"),
    (r"Only $\psi$ displaced ($u_0=0,\ v_0=d$)", 0, 1, "tab:orange", "s"),
]

# ---------------- Graphique ----------------
plt.figure(figsize=(8, 5.5))

for nom, fu, fv, couleur, marqueur in cas:
    # On garde la plus grande des deux erreurs (sur theta et sur psi)
    erreurs = np.array([max(erreur_max(fu * d, fv * d)) for d in ecarts])
    plt.loglog(ecarts, erreurs, marker=marqueur, ms=4, color=couleur, label=nom)

plt.xlabel(r"Initial displacement $d$ from equilibrium [-]")
plt.ylabel("Maximum linearisation error [-]\n"
           r"$\max\,(|\theta_{nl}-\theta_{lin}|,\ |\psi_{nl}-\psi_{lin}|)$")
plt.title(rf"Linearisation error, log-log plot ($0 \leq \tau \leq {duree}$)")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("linearisation_error.png", dpi=200)

plt.show()