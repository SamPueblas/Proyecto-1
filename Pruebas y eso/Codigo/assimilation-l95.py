import numpy as np
import matplotlib.pyplot as plt
import l95grs_release as model

# ==========================================
# 1. FUNCIÓN DEL CICLO IEnKS (Bundle / GN)
# ==========================================
def ienks_cycle(E0, M_step, H_list, y_list, R_inv_list, L, S,
                eps=1e-4, lam=1.03, tol=1e-3, j_max=10):
    M, N = E0.shape
    ones = np.ones((N, 1))

    j = 0
    w = np.zeros((N, 1))
    x0_0 = (E0 @ ones) / N
    A0 = E0 - x0_0 @ ones.T

    while True:
        x0 = x0_0 + A0 @ w
        E_curr = x0 @ ones.T + eps * A0

        grad_J = (N - 1) * w
        Hess_J = (N - 1) * np.eye(N)

        for k in range(1, L + 1):
            E_next = np.empty_like(E_curr)
            for n in range(N):
                E_next[:, n] = M_step(E_curr[:, n], k - 1, k)
            E_curr = E_next

            if k >= (L - S + 1) and y_list[k - 1] is not None:
                H_k = H_list[k - 1]
                y_k = y_list[k - 1].reshape(-1, 1)
                R_k_inv = R_inv_list[k - 1]

                HE_k = np.column_stack([H_k(E_curr[:, n]) for n in range(N)])
                y_bar_k = (HE_k @ ones) / N
                Y_k = (HE_k - y_bar_k @ ones.T) / eps

                innov_k = y_k - y_bar_k
                grad_J = grad_J - Y_k.T @ (R_k_inv @ innov_k)
                Hess_J = Hess_J + Y_k.T @ (R_k_inv @ Y_k)

        dw = np.linalg.solve(Hess_J, grad_J)
        w = w - dw
        j += 1
        if np.linalg.norm(dw) <= tol or j >= j_max:
            break

    x0 = x0_0 + A0 @ w
    eigvals, eigvecs = np.linalg.eigh(Hess_J)
    Hess_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    E0_analysis = x0 @ ones.T + np.sqrt(N - 1) * (A0 @ Hess_inv_sqrt)

    E_S = E0_analysis.copy()
    for k in range(1, S + 1):
        E_next = np.empty_like(E_S)
        for n in range(N):
            E_next[:, n] = M_step(E_S[:, n], k - 1, k)
        E_S = E_next

    x_bar_S = (E_S @ ones) / N
    E_S = x_bar_S @ ones.T + lam * (E_S - x_bar_S @ ones.T)

    return E_S, x0, j

# ==========================================
# 2. CONFIGURACIÓN DEL EXPERIMENTO OSSE
# ==========================================
np.random.seed(42)
model.adaptive_option = False
M = model.M      # 240 variables
G = model.G      # 40 celdas
Dt = model.dt    # 1 hora en unidades Lorenz-95

N_ens = 25       # Tamaño del ensamble (N)
L = 6            # Ventana de suavizado (6 horas)
S = 3            # Desplazamiento de la ventana (3 horas)
total_steps = 120 # 120 horas de experimento

# --- Generar la "Verdad" (Nature Run) ---
x_true_init = model.NewState()
model.time = 0.
for _ in range(500):  # Spinup
    model.Hybrid(x_true_init, Dt)
    model.time += Dt

t_start = model.time
X_true = np.empty((total_steps + L + 1, M))
X_true[0] = x_true_init.copy()

x_curr = x_true_init.copy()
for t in range(1, total_steps + L + 1):
    model.time = t_start + (t - 1) * Dt
    model.Hybrid(x_curr, Dt)
    X_true[t] = x_curr.copy()

# --- Generar Observaciones Ruidosas (cada 3 horas) ---
# Observamos viento (cada 2 celdas) y Ozono O3 (cada 2 celdas)
obs_idx = np.concatenate([np.arange(0, G, 2), np.arange(4*G, 5*G, 2)])
obs_std = np.array([0.8]*20 + [1.5]*20)  # Error obs: 0.8 para viento, 1.5 ppb para O3
R_inv = np.diag(1.0 / (obs_std**2))

def H_obs(x):
    return x[obs_idx]

Y_obs = {}
for t in range(0, total_steps + L + 1, 3):  # Observaciones cada 3 horas
    Y_obs[t] = H_obs(X_true[t]) + np.random.normal(0, obs_std)

# --- Inicializar Ensamble E0 y Corrida Libre (sin filtro) ---
E = np.empty((M, N_ens))
for n in range(N_ens):
    # Perturbación inicial respecto a la verdad
    E[:, n] = X_true[0] + np.random.normal(0, 0.5, M)
    E[:G, n] += np.random.normal(0, 1.5, G)      # Mayor incertidumbre en viento
    E[G:, n] = np.maximum(0.1, E[G:, n])         # Evitar concentraciones negativas

x_free = np.mean(E, axis=1)  # Trayectoria sin asimilación para comparar

# ==========================================
# 3. EJECUCIÓN DEL IEnKS POR VENTANAS
# ==========================================
X_mean = np.empty((total_steps + 1, M))
X_std  = np.empty((total_steps + 1, M))
X_free_traj = np.empty((total_steps + 1, M))

X_mean[0] = np.mean(E, axis=1)
X_std[0]  = np.std(E, axis=1)
X_free_traj[0] = x_free.copy()

for t0 in range(0, total_steps, S):
    # Operador del modelo anclado al inicio de la ventana t0
    def M_step(x_vec, k_prev, k_curr):
        model.time = t_start + (t0 + k_prev) * Dt
        xc = x_vec.copy()
        model.Hybrid(xc, Dt)
        return xc

    # Preparar listas de observaciones para k = 1 ... L
    H_list, y_list, R_inv_list = [], [], []
    for k in range(1, L + 1):
        t_abs = t0 + k
        if t_abs in Y_obs:
            H_list.append(H_obs)
            y_list.append(Y_obs[t_abs])
            R_inv_list.append(R_inv)
        else:
            H_list.append(None)
            y_list.append(None)
            R_inv_list.append(None)

    # Ejecutar un ciclo IEnKS -> avanza el ensamble S pasos
    E_S, _, iters = ienks_cycle(E, M_step, H_list, y_list, R_inv_list, L, S, lam=1.04)

    # Guardar estadísticas intermedias propagando desde E_S hacia atrás o guardando cada S pasos
    # Para visualización continua hora a hora, propagamos E paso a paso durante los S pasos:
    E_step = E.copy()
    # Re-propagamos con el análisis suavizado en t0 (usando E_S en t0+S)
    E = E_S
    X_mean[t0 + S] = np.mean(E, axis=1)
    X_std[t0 + S]  = np.std(E, axis=1)

    # Rellenar pasos intermedios (t0+1 ... t0+S-1) para gráficas continuas
    for step in range(1, S):
        for n in range(N_ens):
            E_step[:, n] = M_step(E_step[:, n], step - 1, step)
        X_mean[t0 + step] = np.mean(E_step, axis=1)
        X_std[t0 + step]  = np.std(E_step, axis=1)

    # Avanzar también la corrida libre (sin asimilación) para comparar
    for step in range(1, S + 1):
        x_free = M_step(x_free, step - 1, step)
        X_free_traj[t0 + step] = x_free.copy()

# ==========================================
# 4. GRÁFICAS DE RESULTADOS
# ==========================================
hours = np.arange(total_steps + 1)
ind = 0  # Celda espacial a inspeccionar (observada en viento y O3, NO observada en NO2 ni ROC)

# --- GRÁFICA 1: Trayectorias en la celda ind=0 ---
fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=130)
plt.subplots_adjust(hspace=0.32, wspace=0.2)

vars_plot = [
    (0, 0, ind,       'Viento (Observado)',       'Unidades Lorenz'),
    (0, 1, 4*G + ind, r'Ozono O$_3$ (Observado)', 'Concentración (ppb)'),
    (1, 0, 3*G + ind, r'NO$_2$ (No observado)',   'Concentración (ppb)'),
    (1, 1, G + ind,   'ROC (No observado)',       'Concentración (ppbC)'),
]

t_obs_plot = [t for t in Y_obs.keys() if t <= total_steps]

for r, c, idx_var, title, ylabel in vars_plot:
    ax = axes[r, c]
    ax.plot(hours, X_true[:total_steps+1, idx_var], 'k-', lw=1.6, label='Verdad (Nature run)')
    ax.plot(hours, X_mean[:, idx_var], 'b-', lw=1.3, label='Análisis IEnKS')
    ax.fill_between(hours,
                    X_mean[:, idx_var] - 2*X_std[:, idx_var],
                    X_mean[:, idx_var] + 2*X_std[:, idx_var],
                    color='blue', alpha=0.18, label='Incertidumbre (±2σ)')
    ax.plot(hours, X_free_traj[:, idx_var], 'g--', lw=1.0, alpha=0.7, label='Sin filtro (Free run)')

    # Pintar puntos rojos si la variable fue observada directamente
    if idx_var in obs_idx:
        pos_in_obs = np.where(obs_idx == idx_var)[0][0]
        y_pts = [Y_obs[t][pos_in_obs] for t in t_obs_plot]
        ax.scatter(t_obs_plot, y_pts, color='red', s=18, zorder=5, label='Observaciones')

    ax.set_title(title, fontweight='bold', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlabel('Tiempo (h)', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.5)
    if r == 0 and c == 0:
        ax.legend(loc='upper right', fontsize=7.5)

plt.savefig('ienks_trayectorias.pdf', bbox_inches='tight')
plt.show()

# --- GRÁFICA 2: Error Cuadrático Medio (RMSE) global ---
rmse_wind_ienks = np.sqrt(np.mean((X_mean[:, :G] - X_true[:total_steps+1, :G])**2, axis=1))
rmse_wind_free  = np.sqrt(np.mean((X_free_traj[:, :G] - X_true[:total_steps+1, :G])**2, axis=1))

rmse_o3_ienks = np.sqrt(np.mean((X_mean[:, 4*G:5*G] - X_true[:total_steps+1, 4*G:5*G])**2, axis=1))
rmse_o3_free  = np.sqrt(np.mean((X_free_traj[:, 4*G:5*G] - X_true[:total_steps+1, 4*G:5*G])**2, axis=1))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=130)

ax1.plot(hours, rmse_wind_free, 'g--', label='Sin asimilación (Free run)')
ax1.plot(hours, rmse_wind_ienks, 'b-', lw=1.6, label='Con IEnKS')
ax1.set_title('RMSE Global - Viento', fontweight='bold')
ax1.set_xlabel('Tiempo (h)')
ax1.set_ylabel('RMSE (Unidades Lorenz)')
ax1.grid(True, linestyle=':', alpha=0.5)
ax1.legend()

ax2.plot(hours, rmse_o3_free, 'g--', label='Sin asimilación (Free run)')
ax2.plot(hours, rmse_o3_ienks, 'b-', lw=1.6, label='Con IEnKS')
ax2.set_title(r'RMSE Global - Ozono (O$_3$)', fontweight='bold')
ax2.set_xlabel('Tiempo (h)')
ax2.set_ylabel('RMSE (ppb)')
ax2.grid(True, linestyle=':', alpha=0.5)
ax2.legend()

plt.savefig('ienks_rmse.pdf', bbox_inches='tight')
plt.show()