import l95grs_release as model
import numpy as np
from scipy.linalg import sqrtm
import random
import math
import matplotlib.pyplot as plt
import assimilation as method
from tqdm.auto import tqdm

###########################
# Se omitiran las primeras 24 hrs

# Parámetros
N_ens = 20
obs_interval_hours = 6
total_hours = 120
burn_in_hours = 24
L = [1,2,3,4,5]
n_obs = [8]
np.random.seed(12345)
model.adaptive_option = True

# Spin-up para que el estado inicial se vuelva una trayectoria útil
x_true_init = model.NewState()
model.time = 0
Dt = model.dt
n_spinup = 500  # 500 hrs de prueba

for _ in range(n_spinup):
    model.Hybrid(x_true_init, Dt)
    model.time += Dt

# Truth run
x_truth_0 = x_true_init.copy()
t_truth_0 = model.time

# Red observacional
def red_obs(n_obs):
    G = model.G
    t_salto = G // n_obs
    celdas_quimicas = []

    for i in range(n_obs):
        celdas_quimicas.append(i * t_salto)

    return celdas_quimicas


# Orden fijo para las variables observadas:
# 1. Viento
# 2. ROC
# 3. NO
# 4. NO2
# 5. O3
# 6. S(N)GN
def red_observacional(n_obs_):
    G = model.G
    celdas_quimicas = red_obs(n_obs_)

    viento = np.arange(G)
    roc = G + np.array(celdas_quimicas)
    no = 2 * G + np.array(celdas_quimicas)
    no2 = 3 * G + np.array(celdas_quimicas)
    o3 = 4 * G + np.array(celdas_quimicas)
    sgn = 5 * G + np.array(celdas_quimicas)

    obs_idx = np.concatenate([viento, roc, no, no2, o3, sgn])

    obs_std = np.concatenate([
        np.full(G, 1.0),
        np.full(n_obs_, 0.1),
        np.full(n_obs_, 0.4),
        np.full(n_obs_, 1.0),
        np.full(n_obs_, 2.0),
        np.full(n_obs_, 0.1),
    ])

    def H_obs(x):
        return x[obs_idx]

    R = np.diag(obs_std**2)
    R_inv = np.diag(1.0 / obs_std**2)

    return obs_idx, obs_std, H_obs, R, R_inv


# Truth run
extra_hours = max(L) * obs_interval_hours
total_truth_hours = total_hours + extra_hours

X_true = np.empty((total_truth_hours + 1, model.M))
X_true[0] = x_truth_0.copy()

x_true = x_truth_0.copy()
model.time = t_truth_0

for t in range(1, total_truth_hours + 1):
    model.Hybrid(x_true, Dt)
    model.time += Dt
    X_true[t] = x_true.copy()


# Observaciones sintéticas
def observaciones_sinteticas(n_obs_):
    obs_idx, obs_std, H_obs, R, R_inv = red_observacional(n_obs_)
    Y_obs = {}

    for t in range(0, total_truth_hours + 1, obs_interval_hours):
        Y_obs[t] = H_obs(X_true[t]) + np.random.normal(0, obs_std)

    return Y_obs, obs_idx, obs_std, H_obs, R, R_inv


# Ensamble inicial
E_base = np.zeros((len(x_truth_0), N_ens))
for m in range(len(x_truth_0)):
    x_truth_init = x_truth_0[m]

    if m < model.G:
        sigma_init = 1.5
    elif m < 2 * model.G:
        sigma_init = 0.1
    elif m < 3 * model.G:
        sigma_init = 0.4
    elif m < 4 * model.G:
        sigma_init = 1.0
    elif m < 5 * model.G:
        sigma_init = 2.0
    else:
        sigma_init = 0.1

    for n in range(N_ens):
        perturbacion = np.random.normal(0, sigma_init)
        E_base[m][n] = x_truth_init + perturbacion


# Las concentraciones no pueden ser negativas.
E_base[model.G:] = np.maximum(0, E_base[model.G:])


# Asimilación
def asm_method(L_, E_base_, Y_obs, H_obs, R, R_inv):
    E = E_base_.copy()
    S = 1
    n_ciclos = total_hours // obs_interval_hours
    X_analysis = np.empty((n_ciclos, model.M))
    t_analysis = np.empty(n_ciclos, dtype=int)

    if L_ == 0:
        for ciclo in range(n_ciclos):
            t_inicio = ciclo * obs_interval_hours
            t_actual = t_truth_0 + t_inicio * Dt
            E_forecast = np.empty_like(E)

            for n in range(N_ens):
                x = E[:, n].copy()
                x[model.G:] = np.maximum(0, x[model.G:])
                model.time = t_actual

                for _ in range(obs_interval_hours):
                    model.Hybrid(x, Dt)
                    model.time += Dt

                E_forecast[:, n] = x

            t_obs = t_inicio + obs_interval_hours
            E = method.etkf_cycle(E_forecast, Y_obs[t_obs], H_obs, R_inv)
            E[model.G:] = np.maximum(0, E[model.G:])
            X_analysis[ciclo] = np.mean(E, axis=1)
            t_analysis[ciclo] = t_obs

    if L_ > 0:
        for ciclo in range(n_ciclos):
            t_inicio = ciclo * obs_interval_hours

            def M_step(x, k_prev, k_curr):
                x_next = x.copy()
                x_next[model.G:] = np.maximum(0, x_next[model.G:])
                model.time = t_truth_0 + (t_inicio + k_prev * obs_interval_hours) * Dt

                for _ in range(obs_interval_hours):
                    model.Hybrid(x_next, Dt)
                    model.time += Dt

                return x_next

            H_list = []
            y_list = []
            R_inv_list = []

            for k in range(1, L_ + 1):
                t_obs = t_inicio + k * obs_interval_hours
                H_list.append(H_obs)
                y_list.append(Y_obs[t_obs])
                R_inv_list.append(R_inv)

            E, _, _, diagnostico = method.ienks_n_cycle(
                E,
                M_step,
                H_list,
                y_list,
                R_inv_list,
                L_,
                S,
                return_diagnostics=True,
            )

            print("\n--- DIAGNÓSTICO IEnKS-N ---")
            print("Iteraciones:", diagnostico["iterations"])
            print("Aceptadas:", diagnostico["accepted"])
            print("Rechazadas:", diagnostico["rejected"])
            print("Motivo de parada:", diagnostico["convergence_reason"])
            print("Norma final del gradiente:", diagnostico["final_grad_norm"])
            print("Autovalor mínimo:", diagnostico["hess_min"])
            print("Autovalor máximo:", diagnostico["hess_max"])
            print("Hessiano positivo:", diagnostico["hess_positive"])

            for paso in diagnostico["history"]:
                print(
                    f"Iteración: {paso['iteration']:2d} | "
                    f"Costo: {paso['cost']:.6e} | "
                    f"Gradiente: {paso['grad_norm']:.6e} | "
                    f"Delta: {paso['delta_norm']:.6e} | "
                    f"Rho: {paso['rho']:.6e} | "
                    f"Mu: {paso['mu']:.6e} | "
                    f"Aceptada: {paso['accepted']}"
                )

            E[model.G:] = np.maximum(0, E[model.G:])
            t_obs = t_inicio + S * obs_interval_hours
            X_analysis[ciclo] = np.mean(E, axis=1)
            t_analysis[ciclo] = t_obs

    return X_analysis, t_analysis


# RMSE
def RMSE(L_, n_obs_, X_analysis, t_analysis, X_true, G):
    sigma_obs = [1.0, 0.1, 0.4, 1.0, 2.0, 0.1]
    rmse = np.zeros(6)
    rmse_normalizado = np.zeros(6)

    inicio = burn_in_hours // obs_interval_hours
    X_analysis = X_analysis[inicio:]
    t_analysis = t_analysis[inicio:]

    X_true_analysis = X_true[t_analysis]

    for r in range(6):
        X_a = X_analysis[:, r * G:(r + 1) * G]
        X_t = X_true_analysis[:, r * G:(r + 1) * G]

        rmse[r] = np.sqrt(np.mean((X_a - X_t)**2))
        rmse_normalizado[r] = rmse[r] / sigma_obs[r]

    return L_, n_obs_, rmse, rmse_normalizado


# Corridas de la Fig. 8
G = model.G
rmse_resultados = np.zeros((len(L), len(n_obs), 6))
rmse_normalizados = np.zeros((len(L), len(n_obs), 6))

for j, n_obs_ in enumerate(tqdm(n_obs, desc="Observaciones")):
    Y_obs, _, _, H_obs, R, R_inv = observaciones_sinteticas(n_obs_)

    for i, L_ in enumerate(tqdm(L, desc=f"n_obs={n_obs_}", leave=False)):
        X_analysis, t_analysis = asm_method(
            L_, E_base, Y_obs, H_obs, R, R_inv
        )

        _, _, rmse, rmse_normalizado = RMSE(
            L_, n_obs_, X_analysis, t_analysis, X_true, G
        )

        rmse_resultados[i, j] = rmse
        rmse_normalizados[i, j] = rmse_normalizado


# Figura equivalente a la Fig. 8
nombres = ["Viento", "ROC", "NO", "NO2", "O3", "S(N)GN"]
fig, axes = plt.subplots(3, 2, figsize=(11, 11), sharex=True)
axes = axes.ravel()

for r in range(6):
    for i, L_ in enumerate(L):
        etiqueta = "L=0 (ETKF)" if L_ == 0 else f"L={L_} (IEnKS)"
        axes[r].plot(
            n_obs,
            rmse_normalizados[i, :, r],
            marker="o",
            linewidth=1.8,
            label=etiqueta,
        )

    axes[r].set_title(nombres[r])
    axes[r].set_ylabel("RMSE normalizado")
    axes[r].grid(True, linestyle=":", alpha=0.6)
    axes[r].legend(fontsize=8)

axes[4].set_xlabel("Número de observaciones químicas")
axes[5].set_xlabel("Número de observaciones químicas")
fig.suptitle("RMSE de análisis: efecto del número de observaciones químicas", y=0.995)
fig.tight_layout()
fig.savefig("figure8_rmse.png", dpi=200, bbox_inches="tight")
fig.savefig("figure8_rmse.pdf", bbox_inches="tight")
plt.show()
