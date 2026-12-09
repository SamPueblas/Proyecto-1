import time
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib.pyplot as plt
from tqdm import tqdm
import l95grs_release as model
import assimilation2 as method

# Parámetros calibrados para ~2 h 15 min (máx. 2.5 h)
N_ens = 80               # Mismo tamaño estable que ya probaste (20% más rápido que 100)
obs_interval_hours = 3   # Intervalo de 3 h de la Fig. 8
total_hours = 180        # 60 ciclos en total
burn_in_hours = 30       # 10 ciclos de burn-in -> 50 ciclos evaluados (2.5x más que la prueba rápida)
L = [0, 1, 5]
n_obs = [1, 2, 4, 5, 8, 10, 20, 40]
lam = 1.035           # Inflación calibrada para N_ens = 100   # Incluye cobertura alta (20) para ver la caída de NO
np.random.seed(31416)
# 1. Spin-up
Dt = model.dt
SPINUP_HOURS = 500


def set_hour(h):
    """Fija model.time en la hora absoluta h (entera).

    k3_def usa int(time*120)%24; acumular model.time += Dt produce valores como
    523.9999 y desplaza la fotólisis una hora entre verdad y ensamble (error de
    modelo). Usar el centro de la hora hace el índice exacto y reproducible.
    """
    model.time = (h + 0.5) * Dt


x_true_init = model.NewState()
for h in range(SPINUP_HOURS):
    set_hour(h)
    model.Hybrid(x_true_init, Dt)

x_truth_0 = x_true_init.copy()


def red_observacional(n_obs_):
    G = model.G
    t_salto = G // n_obs_
    celdas_quimicas = [i * t_salto for i in range(n_obs_)]

    obs_idx = np.concatenate([
        np.arange(G),
        G + np.array(celdas_quimicas),
        2 * G + np.array(celdas_quimicas),
        3 * G + np.array(celdas_quimicas),
        4 * G + np.array(celdas_quimicas),
        5 * G + np.array(celdas_quimicas),
    ])

    obs_cells = np.concatenate([
        np.arange(G),
        np.tile(celdas_quimicas, 5),
    ])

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

    R_inv = np.diag(1.0 / obs_std**2)
    return obs_cells, obs_std, H_obs, R_inv


# 2. Truth run
extra_hours = max(L) * obs_interval_hours
total_truth_hours = total_hours + extra_hours

X_true = np.empty((total_truth_hours + 1, model.M))
X_true[0] = x_truth_0.copy()
x_true = x_truth_0.copy()
for t in range(1, total_truth_hours + 1):
    set_hour(SPINUP_HOURS + t - 1)
    model.Hybrid(x_true, Dt)
    X_true[t] = x_true.copy()


def observaciones_sinteticas(n_obs_):
    obs_cells, obs_std, H_obs, R_inv = red_observacional(n_obs_)
    Y_obs = {}
    for t in range(0, total_truth_hours + 1, obs_interval_hours):
        Y_obs[t] = H_obs(X_true[t]) + np.random.normal(0, obs_std)
    return Y_obs, obs_cells, H_obs, R_inv


# 3. Ensamble inicial
E_base = np.zeros((model.M, N_ens))
sigmas_init = [1.5, 0.1, 0.4, 1.0, 2.0, 0.1]
for r in range(6):
    sl = slice(r * model.G, (r + 1) * model.G)
    E_base[sl] = x_truth_0[sl, None] + np.random.normal(0, sigmas_init[r], size=(model.G, N_ens))

E_base[model.G:] = np.maximum(0.0, E_base[model.G:])


# 4. Ciclo de asimilación
def asm_method(L_, E_base_, Y_obs, H_obs, R_inv, obs_cells, n_obs_, lam=1.08):
    E = E_base_.copy()
    S = 1
    G = model.G
    # Radio de localización: cubre el espaciado entre observaciones químicas
    r_loc = max(4.0, G / n_obs_ / 2.0)
    n_ciclos = total_hours // obs_interval_hours
    X_analysis = np.empty((n_ciclos, model.M))
    t_analysis = np.empty(n_ciclos, dtype=int)

    if L_ == 0:
        for ciclo in range(n_ciclos):
            t_inicio = ciclo * obs_interval_hours
            E_forecast = np.empty_like(E)

            for n in range(N_ens):
                x = E[:, n].copy()
                x[G:] = np.maximum(0.0, x[G:])
                for s in range(obs_interval_hours):
                    set_hour(SPINUP_HOURS + t_inicio + s)
                    model.Hybrid(x, Dt)
                E_forecast[:, n] = x

            t_obs = t_inicio + obs_interval_hours
            E = method.letkf_cycle(E_forecast, Y_obs[t_obs], H_obs, R_inv, G, obs_cells, r_loc=r_loc, lam=lam)

            E[G:] = np.maximum(0.0, E[G:])

            X_analysis[ciclo] = np.mean(E, axis=1)
            t_analysis[ciclo] = t_obs

    else:
        for ciclo in range(n_ciclos):
            t_inicio = ciclo * obs_interval_hours

            def M_step(x, k_prev, k_curr):
                x_next = x.copy()
                x_next[G:] = np.maximum(0.0, x_next[G:])
                h0 = SPINUP_HOURS + t_inicio + k_prev * obs_interval_hours
                for s in range(obs_interval_hours):
                    set_hour(h0 + s)
                    model.Hybrid(x_next, Dt)
                return x_next

            H_list, y_list, R_inv_list = [], [], []
            for k in range(1, L_ + 1):
                t_obs = t_inicio + k * obs_interval_hours
                H_list.append(H_obs)
                y_list.append(Y_obs[t_obs])
                R_inv_list.append(R_inv)

            E, _, j = method.local_ienks_cycle(
                E,
                M_step,
                H_list,
                y_list,
                R_inv_list,
                G,
                obs_cells,
                L_,
                S,
                r_loc=r_loc,
                eps=1e-4,
                lam=lam,
                tol=1e-3,
                j_max=3,
            )

            E[G:] = np.maximum(0.0, E[G:])
            t_obs = t_inicio + S * obs_interval_hours
            X_analysis[ciclo] = np.mean(E, axis=1)
            t_analysis[ciclo] = t_obs

    return X_analysis, t_analysis

def calcular_rmse(X_analysis, t_analysis, X_true, G):
    sigma_obs = [1.0, 0.1, 0.4, 1.0, 2.0, 0.1]
    rmse = np.zeros(6)
    rmse_norm = np.zeros(6)

    inicio = burn_in_hours // obs_interval_hours
    X_a_eval = X_analysis[inicio:]
    X_t_eval = X_true[t_analysis[inicio:]]

    for r in range(6):
        X_a = X_a_eval[:, r * G:(r + 1) * G]
        X_t = X_t_eval[:, r * G:(r + 1) * G]
        rmse[r] = np.sqrt(np.mean((X_a - X_t)**2))
        rmse_norm[r] = rmse[r] / sigma_obs[r]

    return rmse, rmse_norm


# 5. Ejecución
G = model.G
rmse_sin_norm = np.zeros((len(L), len(n_obs), 6))
rmse_normalizados = np.zeros((len(L), len(n_obs), 6))
t0_global = time.time()

for j, n_obs_ in enumerate(tqdm(n_obs, desc="n_obs")):
    Y_obs, obs_cells, H_obs, R_inv = observaciones_sinteticas(n_obs_)

    for i, L_ in enumerate(L):
        t0_caso = time.time()
        X_analysis, t_analysis = asm_method(
            L_, E_base, Y_obs, H_obs, R_inv, obs_cells, n_obs_, lam=lam
        )
        rmse, rmse_norm = calcular_rmse(X_analysis, t_analysis, X_true, G)
        rmse_sin_norm[i, j] = rmse
        rmse_normalizados[i, j] = rmse_norm
        dt_caso = time.time() - t0_caso

        tqdm.write(
            f"[n_obs={n_obs_}, L={L_}] ({dt_caso:.1f}s) | RMSE norm -> "
            f"Viento:{rmse_norm[0]:.2f}, ROC:{rmse_norm[1]:.2f}, "
            f"NO:{rmse_norm[2]:.2f}, NO2:{rmse_norm[3]:.2f}, "
            f"O3:{rmse_norm[4]:.2f}, S(N)GN:{rmse_norm[5]:.2f}"
        )

    np.save("rmse_sin_norm.npy", rmse_sin_norm)
    np.save("rmse_norm_rapido.npy", rmse_normalizados)

# 6. Gráfica
nombres = ["Viento", "ROC", "NO", "NO2", "O3", "S(N)GN"]
fig, axes = plt.subplots(3, 2, figsize=(11, 11), sharex=True)
axes = axes.ravel()

for r in range(6):
    for i, L_ in enumerate(L):
        etiqueta = "L=0" if L_ == 0 else f"L={L_}"
        axes[r].plot(
            n_obs,
            rmse_normalizados[i, :, r],
            marker="o",
            linewidth=1.8,
            label=etiqueta,
        )
    axes[r].set_title(nombres[r])
    axes[r].set_ylabel("RMSE normalizado")
    axes[r].set_xticks(n_obs)
    axes[r].grid(True, linestyle=":", alpha=0.6)
    axes[r].legend(fontsize=8)

axes[4].set_xlabel("Número de observaciones químicas")
axes[5].set_xlabel("Número de observaciones químicas")
fig.suptitle("Validación rápida: RMSE normalizado (Local ETKF vs Local IEnKS)", y=0.995)
fig.tight_layout()
fig.savefig("validacion_rapida_rmse.png", dpi=200, bbox_inches="tight")
plt.show()