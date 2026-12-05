import csv
import numpy as np
import matplotlib.pyplot as plt
import l95grs_release as model
import assimilation as method

np.random.seed(67)
model.adaptive_option = True

N_ens = 20
G = model.G
M = model.M
Dt = model.dt
obs_interval_hours = 6
n_spinup = 500
total_hours = 24
n_obs = 8
L = 5
S = 1
sigma_obs = np.array([1.0, 0.1, 0.4, 1.0, 2.0, 0.1])


# Truth run
x_true_init = model.NewState()
model.time = 0.0

for _ in range(n_spinup):
    model.Hybrid(x_true_init, Dt)
    model.time += Dt

x_truth_0 = x_true_init.copy()
t_truth_0 = model.time

total_truth_hours = total_hours + L * obs_interval_hours
X_true = np.empty((total_truth_hours + 1, M))
X_true[0] = x_truth_0.copy()

x_true = x_truth_0.copy()
model.time = t_truth_0

for t in range(1, total_truth_hours + 1):
    model.Hybrid(x_true, Dt)
    model.time += Dt
    X_true[t] = x_true.copy()


# Red observacional con ocho celdas químicas.
celdas_quimicas = np.array([i * (G // n_obs) for i in range(n_obs)])
obs_idx = np.concatenate([
    np.arange(G),
    G + celdas_quimicas,
    2 * G + celdas_quimicas,
    3 * G + celdas_quimicas,
    4 * G + celdas_quimicas,
    5 * G + celdas_quimicas,
])

obs_std = np.concatenate([
    np.full(G, 1.0),
    np.full(n_obs, 0.1),
    np.full(n_obs, 0.4),
    np.full(n_obs, 1.0),
    np.full(n_obs, 2.0),
    np.full(n_obs, 0.1),
])
R_inv = np.diag(1.0 / obs_std**2)


def H_obs(x):
    return x[obs_idx]


Y_obs = {}
for t in range(0, total_truth_hours + 1, obs_interval_hours):
    Y_obs[t] = H_obs(X_true[t]) + np.random.normal(0, obs_std)


# Ensamble inicial base.
E_base = np.zeros((M, N_ens))
for m in range(M):
    if m < G:
        sigma_init = 1.5
    elif m < 2 * G:
        sigma_init = 0.1
    elif m < 3 * G:
        sigma_init = 0.4
    elif m < 4 * G:
        sigma_init = 1.0
    elif m < 5 * G:
        sigma_init = 2.0
    else:
        sigma_init = 0.1

    E_base[m] = x_truth_0[m] + np.random.normal(0, sigma_init, N_ens)

E_base[G:] = np.maximum(0, E_base[G:])


# Ejecuta una variante durante todos los ciclos.
def correr_ienks(nombre):
    E = E_base.copy()
    registros = []
    n_ciclos = total_hours // obs_interval_hours

    for ciclo in range(n_ciclos):
        t_inicio = ciclo * obs_interval_hours

        def M_step(x, k_prev, k_curr):
            x_next = x.copy()
            x_next[G:] = np.maximum(0, x_next[G:])
            model.time = t_truth_0 + (t_inicio + k_prev * obs_interval_hours) * Dt

            for _ in range(obs_interval_hours):
                model.Hybrid(x_next, Dt)
                model.time += Dt

            return x_next

        H_list = []
        y_list = []
        R_inv_list = []

        for k in range(1, L + 1):
            t_obs = t_inicio + k * obs_interval_hours
            H_list.append(H_obs)
            y_list.append(Y_obs[t_obs])
            R_inv_list.append(R_inv)

        try:
            if nombre == "IEnKS":
                E, _, j = method.ienks_cycle(
                    E,
                    M_step,
                    H_list,
                    y_list,
                    R_inv_list,
                    L,
                    S,
                    eps=1e-4,
                    lam=1.0,
                    tol=1e-3,
                    j_max=10,
                )
            else:
                E, _, j = method.ienks_n_cycle(
                    E,
                    M_step,
                    H_list,
                    y_list,
                    R_inv_list,
                    L,
                    S,
                    eps=1e-4,
                    tol=1e-3,
                    j_max=20,
                    tau=1e-3,
                )
        except np.linalg.LinAlgError as error:
            registros.append([nombre, ciclo + 1, t_inicio + S * obs_interval_hours, np.nan, np.nan, "FALLO", str(error)])
            print(nombre, "ciclo=", ciclo + 1, "FALLO", error)
            break

        E[G:] = np.maximum(0, E[G:])
        t_analysis = t_inicio + S * obs_interval_hours
        x_analysis = np.mean(E, axis=1)

        rmse_normalizado = []
        for r in range(6):
            inicio = r * G
            final = (r + 1) * G
            rmse = np.sqrt(np.mean((x_analysis[inicio:final] - X_true[t_analysis, inicio:final])**2))
            rmse_normalizado.append(rmse / sigma_obs[r])

        rmse_promedio = np.mean(rmse_normalizado)
        limite = 10 if nombre == "IEnKS" else 20
        estado = "MAXIMO" if j == limite else "termino"
        registros.append([nombre, ciclo + 1, t_analysis, j, rmse_promedio, estado, ""])

        print(
            nombre,
            "ciclo=", ciclo + 1,
            "hora=", t_analysis,
            "iteraciones=", j,
            estado,
            "RMSE_promedio=", rmse_promedio,
        )

    return registros


registros = correr_ienks("IEnKS") + correr_ienks("IEnKS-N")


with open("prueba_ienks_n.csv", "w", newline="") as archivo:
    escritor = csv.writer(archivo)
    escritor.writerow([
        "metodo",
        "ciclo",
        "hora_analysis",
        "iteraciones",
        "rmse_normalizado_promedio",
        "estado",
        "mensaje",
    ])
    escritor.writerows(registros)


fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for nombre in ["IEnKS", "IEnKS-N"]:
    datos = [fila for fila in registros if fila[0] == nombre and np.isfinite(fila[3])]
    if len(datos) == 0:
        continue

    ciclos = [fila[1] for fila in datos]
    iteraciones = [fila[3] for fila in datos]
    rmse_promedio = [fila[4] for fila in datos]

    axes[0].plot(ciclos, iteraciones, marker="o", label=nombre)
    axes[1].plot(ciclos, rmse_promedio, marker="o", label=nombre)

axes[0].axhline(10, color="tab:blue", linestyle="--", alpha=0.6, label="j_max IEnKS")
axes[0].axhline(20, color="tab:orange", linestyle="--", alpha=0.6, label="j_max IEnKS-N")
axes[0].set_title("Pasos de optimización")
axes[0].set_xlabel("Ciclo de asimilación")
axes[0].set_ylabel("Iteraciones o intentos")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend()

axes[1].set_title("RMSE normalizado promedio")
axes[1].set_xlabel("Ciclo de asimilación")
axes[1].set_ylabel("Promedio sobre las seis variables")
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend()

fig.suptitle("Comparación IEnKS estándar e IEnKS-N: L=5, n_obs=8")
fig.tight_layout()
fig.savefig("prueba_ienks_n.png", dpi=200, bbox_inches="tight")
plt.show()
