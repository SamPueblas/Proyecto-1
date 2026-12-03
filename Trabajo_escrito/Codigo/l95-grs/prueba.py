import l95grs_release as model
import numpy as np
from scipy.linalg import sqrtm
import random
import math
import assimilation as method


# Parámetros
N_ens = 20
obs_interval_hours = 6
L = [0, 1, 5]
n_obs = [1, 2, 4, 5, 8, 10, 20, 40]
np.random.seed(12345)

# Spin-up para que el estaod inicial se vuelva una trayectoria útil
x_true_init = model.NewState()
model.time = 0
Dt = model.dt
n_spinup = 500 #500 hrs de prueba

for _ in range(n_spinup):
    model.Hybrid(x_true_init, Dt)
    model.time += Dt

# Truth run
x_truth_0 = x_true_init.copy() # Esto porque model.Hybrdi modifica x_true_inmit directamente, entonces necesitamos trabajar con el estado inicial
t_truth_0 = model.time

# Red observacional
def red_obs(n_obs):
    G = model.G
    t_salto = G // n_obs
    celdas_quimicas = []
    for i in range(n_obs):
        celdas_quimicas.append(i * t_salto)

    return celdas_quimicas

# Orden fijo para las variables obervadas (importante a seguir):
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

    obs_std = np.concatenate([np.full(G, 1.0),
        np.full(n_obs_, 0.1),
        np.full(n_obs_, 0.4),
        np.full(n_obs_, 1.0),
        np.full(n_obs_, 2.0),
        np.full(n_obs_, 0.1),])

    def H_obs(x):
        return x[obs_idx]

    R = np.diag(obs_std**2)
    R_inv = np.diag(1.0 / obs_std**2)

    return obs_idx, obs_std, H_obs, R, R_inv


# Observaciones sintéticas
for m in n_obs:
    obs_idx, obds_std, H, R, R_inv = red_observacional(m)
    
