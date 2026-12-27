# Projet Modelling and System Analysis

# Import de librairies
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# Précision

précision_relative = 1e-6
précision_absolue = 1e-8

# Durée de la simulation
duréeSimulation = 30

# Conditions initiales 
theta = 1
psi = -0.5
vitesseDeRotation = 0
vitesseDeVariabilitéDuRapportDeLongueur = 0

# Conditions initiales linéarisation 
u0 = 1
v0 = -1
u1 = 0
v1 = 0

# Choix des valeurs de paramètres adimensionnels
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

parametres_adim = (gamma, mu, xi, lambdA, nu, sigma, alpha, delta, eta, pi)


# Définition de la fonction 
def fonction_epsilon(sigma, y3, xi, alpha, y1):
    epsilon = 1 - sigma/np.sqrt(y3**2 + xi**2 + alpha**2 - 2 * xi * y3 * np.sin(y1) - 2 * alpha * xi * np.cos(y1))
    return epsilon

# Définition de la fonction que solve_ivp va utiliser 
def systeme_4_equations(tau, U, gamma, mu, xi, lambdA, nu, sigma, alpha, delta, eta, pi):
    y1, y2, y3, y4 = U


    # Ecriture des 4 équations différentielles
    dy1_dtau = y2
    dy2_dtau = 4*pi**2 *(delta * eta / sigma) * fonction_epsilon(sigma, y3, xi, alpha, y1) * (y3 * np.cos(y1) - alpha * np.sin(y1)) - 4 * pi**2 * np.sin(y1)
    dy3_dtau = y4
    dy4_dtau = 1 / (mu**2) * 4 * pi**2 * (1 - y3 - lambdA) - 1 / (gamma**2) * fonction_epsilon(sigma, y3, xi, alpha, y1) * 4 * pi**2 * (y3 - xi * np.sin(y1)) - nu * y4

    return(dy1_dtau, dy2_dtau, dy3_dtau, dy4_dtau)




# Définition des conditions initiales 
U0 = [theta, vitesseDeRotation, psi, vitesseDeVariabilitéDuRapportDeLongueur]

# Intervalle de temps (durée de la simulation)
t_span = (0, duréeSimulation)

solution = solve_ivp(
    systeme_4_equations, 
    t_span, 
    U0,
    args=parametres_adim, 
    method='RK45', 
    rtol=précision_relative, 
    atol=précision_absolue
)


temps = solution.t
y1_sol = solution.y[0]
y2_sol = solution.y[1]
y3_sol = solution.y[2]
y4_sol = solution.y[3]

#-----------------Fourier-----------------------------------------------------

#---Maillage---------
nombreDePoints = 400000
fenetrage = duréeSimulation   # on couvre toute la durée simulée

t_eval = np.linspace(0, fenetrage, nombreDePoints)
dt = t_eval[1] - t_eval[0]

y1_interp = np.interp(t_eval, temps, y1_sol)
y3_interp = np.interp(t_eval, temps, y3_sol)

#---Fenetrage-----
fenetrageHann = np.hanning(nombreDePoints)

# Transformée de Fourier
solFourier_y1 = np.fft.rfft(y1_interp * fenetrageHann)
solFourier_y3 = np.fft.rfft(y3_interp * fenetrageHann)
frequences = np.fft.rfftfreq(nombreDePoints, d=dt)

amplitude_y1 = 2 * np.abs(solFourier_y1) / np.sum(fenetrageHann)
amplitude_y3 = 2 * np.abs(solFourier_y3) / np.sum(fenetrageHann)

amplitude_y1[0] /= 2
amplitude_y3[0] /= 2



# ---------------- ENERGIE ----------------------------------------------------

# Calcul de la norme ||r||

norm_r = np.sqrt(y3_sol**2 + xi**2 + alpha**2 - 2 * xi * y3_sol * np.sin(y1_sol) - 2 * xi * alpha * np.cos(y1_sol))


# Energie cinétique 

Ek = (gamma**2 / sigma) * (y4_sol**2) + (xi / (delta * eta)) * (y2_sol**2)

# Energie potentiel 

Ep = (4 * pi**2 * gamma**2 * (1 - y3_sol - lambdA)**2) / (mu**2 * sigma) + (4 * pi**2 * (norm_r - sigma)**2) / sigma - (8 * pi**2 * xi * np.cos(y1_sol)) / (delta * eta) - (8 * pi**2 * gamma**2 * xi * alpha) / (eta * sigma)
Ep_rel = Ep - Ep[0]

# Energie totale

E_totale = Ek + Ep_rel


#---------------------- Racines -------------------------------------------------------


def equations(variables) : 

    theta_0, psi_0 = variables 

    eq1 = 4*pi**2 *(delta * eta / sigma) * fonction_epsilon(sigma, psi_0, xi, alpha, theta_0)*(psi_0 * np.cos(theta_0) - alpha * np.sin(theta_0)) - 4 * pi**2 * np.sin(theta_0)
    eq2 = 1 / (mu**2) * 4 * pi**2 * (1 - psi_0 - lambdA) - 1 / (gamma**2) * fonction_epsilon(sigma, psi_0, xi, alpha, theta_0) * 4 * pi**2 * (psi_0 - xi * np.sin(theta_0))

    return [eq1, eq2]


valeurs_initial = [-2, 0]         # theta* et Psi* 

solution_eq, info, ier, msg = fsolve(
    equations, valeurs_initial,
    xtol=1e-12,
    full_output=True
)

print("Message :", msg)
print("Résidu :", equations(solution_eq))
print(f"theta* = {solution_eq[0]}, psi* = {solution_eq[1]}")




# ----------------------- Linéarisation (théta = 0 et psi = 0.5) -----------------------

def systheme_2_equation_lineaire(tau, X, gamma, mu, xi, lambdA, nu, sigma, alpha, delta, eta, pi):

    u0, v0, u1, v1 = X

    Omega1 = 2 * pi
    Omega2 = pi * np.sqrt(10)

    a1 = (u0 + v0) / 3
    a2 = (u0 - 2 * v0) / 3
    b1 = (u1 + v1) / (6 * pi)
    b2 = (u1 - 2 * v1) / (3 * pi * np.sqrt(10))

    P1 = a1 * np.cos(Omega1 * tau) + b1 * np.sin(Omega1 * tau)
    P2 = a2 * np.cos(Omega2 * tau) + b2 * np.sin(Omega2 * tau)

    u_thau = 2 * P1 + P2
    v_thau = P1 - P2

    return (u_thau, v_thau)

X0 = [u0,v0,u1,v1]

u_lin, v_lin = systheme_2_equation_lineaire(temps, X0, *parametres_adim)

theta_lin = u_lin           
psi_lin   = 0.5 + v_lin  




# -------------------------------------------------------------------------------------
# -------------------- Plot -----------------------------------------------------------
# -------------------------------------------------------------------------------------


# ---------------------  Graphique : theta et psi en fonction de thau -----------------
plt.figure(1, figsize=(7, 5))
plt.plot(temps, y1_sol, label=r"$\theta(\tau)$", color="tab:blue")
plt.plot(temps, y3_sol, label=r"$\psi(\tau)$", color="tab:orange")
plt.xlabel(r"$\tau$")
plt.ylabel("Values of " + r"$\theta$" + " and " + r"$\psi$")
plt.title(r"Evolution of $\theta$ and $\psi$ as a function of $\tau$")
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("resultats_simulation.png"); 


# -------------------- Graphique : énergie en fonction de thau -------------------------

plt.figure(2, figsize=(7, 5))
plt.plot(temps, E_totale, label="Total Energy", color="black")
plt.plot(temps, Ek, label="Kinetic Energy", color="tab:red")
plt.plot(temps, Ep_rel, label="Potential Energy", color="tab:green")
plt.xlabel(r"$\tau$")
plt.ylabel("Energy")
plt.legend()
plt.tight_layout()
plt.savefig("resultats_energie.png")


# ---------------------  Graphique : theta_lin et psi_lin en fonction de thau -----------------

plt.figure(3, figsize=(7, 5))
plt.plot(temps, theta_lin, label=r"$\theta_{lin}(\tau)$", color="tab:blue")
plt.plot(temps, psi_lin, label=r"$\psi_{lin}(\tau)$", color="tab:orange")
plt.plot(temps, y1_sol, "--", label=r"$\theta_{nl}(\tau)$", color="magenta")
plt.plot(temps, y3_sol, "--", label=r"$\psi_{nl}(\tau)$", color="tab:green")
plt.xlabel(r"$\tau$")
plt.ylabel("Values of " + r"$\theta$" + " and " + r"$\psi$")
plt.title(r"Linearized / non-linear comparison")
plt.ylim(-0.9, 0.9)
plt.legend(loc="lower right", ncol=2)
plt.tight_layout()
plt.savefig("resultats_equations_lineaire.png")



# ---------------- Graphique : portraits de phase ------------------------------------------

fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Portrait de phase de theta
ax1.plot(y1_sol, y2_sol, color="tab:blue", lw=0.8)
ax1.plot(y1_sol[0], y2_sol[0], "go", label="start")
ax1.plot(y1_sol[-1], y2_sol[-1], "rs", label="arrival")
ax1.set_xlabel(r"$\theta$")
ax1.set_ylabel(r"$d\theta/d\tau$")
ax1.set_title(r"Phase portrait of $\theta$")
ax1.grid(alpha=0.3)
ax1.legend()

# Portrait de phase de psi
ax2.plot(y3_sol, y4_sol, color="tab:orange", lw=0.8)
ax2.plot(y3_sol[0], y4_sol[0], "go", label="start")
ax2.plot(y3_sol[-1], y4_sol[-1], "rs", label="arrival")
ax2.set_xlabel(r"$\psi$")
ax2.set_ylabel(r"$d\psi/d\tau$")
ax2.set_title(r"Phase portrait of $\psi$")
ax2.grid(alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("portraits_de_phase.png")


# Graphique : trajectoire dans le plan (theta, psi) 
plt.figure(figsize=(7, 5))
plt.plot(y1_sol, y3_sol, color="tab:purple", lw=0.8, label="trajectory")
plt.plot(y1_sol[0], y3_sol[0], "go", label="start")
plt.plot(y1_sol[-1], y3_sol[-1], "rs", label="arrival")
plt.xlabel(r"$\theta$")
plt.ylabel(r"$\psi$")
plt.title(r"Trajectory in the plane $(\theta,\psi)$")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("trajectoire_theta_psi.png")


# ---------------- Graphique : Fourrier ------------------------------------------


plt.figure(figsize=(10, 5))
plt.stem(frequences, amplitude_y1, linefmt="tab:blue", markerfmt="o", basefmt=" ")
plt.xlabel(r"Frequency [$\tau^{-1}$]", fontsize=12)
plt.ylabel(r"Amplitude of $\theta$", fontsize=12)
plt.title(r"Spectrum of $\theta$ (rfft)", fontsize=16)
plt.xlim(0, 5)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Fourrier_theta.png", dpi=200)


plt.figure(figsize=(10, 5))
plt.stem(frequences, amplitude_y3, linefmt="tab:orange", markerfmt="o", basefmt=" ")
plt.xlabel(r"Frequency [$\tau^{-1}$]", fontsize=12)
plt.ylabel(r"Amplitude of $\psi$", fontsize=12)
plt.title(r"Spectrum of $\psi$ (rfft)", fontsize=16)
plt.xlim(0, 5)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Fourrier_psi.png", dpi=200)



plt.show()   






